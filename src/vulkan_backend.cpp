#include "vulkan_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>

namespace n2 {

namespace {
const uint32_t kSpvNf4[] =
#include "matvec_nf4.inc"
    ;
const uint32_t kSpvNf5[] =
#include "matvec_nf5.inc"
    ;
const uint32_t kSpvNf3[] =
#include "matvec_nf3.inc"
    ;
const uint32_t kSpvHyb[] =
#include "matvec_hyb.inc"
    ;

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

constexpr uint32_t kXSizeFloats = 65536;
constexpr uint32_t kOutSizeFloats = 524288;
constexpr uint32_t kLocalSize = 64;

struct PC {
  uint32_t pay_off, aux_off, x_off, out_off, al_off, out_dim, in_dim, r;
};
static_assert(sizeof(PC) == 32, "push constant size");

struct PHyb {
  uint32_t pay_off, x_off, out_off, out_dim, in_dim, ex_count, x_stride, reserved;
  uint32_t er[8], eoff[8], eal[8];
};
static_assert(sizeof(PHyb) == 128, "hybrid push constant size");

}  // namespace

struct VulkanBackend::Impl {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family = 0;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pl = VK_NULL_HANDLE;
  VkShaderModule modules[4] = {};
  VkPipeline pipelines[4] = {};

  struct Chunk {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t* map = nullptr;
    size_t size = 0;
  };
  std::vector<Chunk> chunks;
  VkBuffer x_buf = VK_NULL_HANDLE, out_buf = VK_NULL_HANDLE, dummy_buf = VK_NULL_HANDLE;
  VkBuffer lut32_buf = VK_NULL_HANDLE, lut128k_buf = VK_NULL_HANDLE;
  VkDeviceMemory x_mem = VK_NULL_HANDLE, out_mem = VK_NULL_HANDLE, dummy_mem = VK_NULL_HANDLE;
  VkDeviceMemory lut32_mem = VK_NULL_HANDLE, lut128k_mem = VK_NULL_HANDLE;
  float* x_map = nullptr;
  float* out_map = nullptr;
  float* lut32_map = nullptr;
  float* lut128k_map = nullptr;
  uint32_t mem_type = ~0u;
  uint64_t max_alloc = 0;
  uint64_t max_storage_range = 0;
  std::string dev_name;
  std::string info;
  uint64_t weight_bytes = 0;
  double wait_ms = 0.0;
  uint64_t batches = 0;
  std::unordered_map<const void*, VulkanBackend::GpuSpan> spans;

  uint32_t find_mem_type(const VkMemoryRequirements& req, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    VkMemoryPropertyFlags best_flags = 0;
    uint32_t best = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if (!(req.memoryTypeBits & (1u << i))) continue;
      const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
      if ((f & want) == want) {
        // Prefer the HOST_CACHED variant for CPU readback? For unified memory both
        // work; HOST_CACHED can be faster for reads, plain coherent for writes.
        if (best == ~0u || (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) < (best_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
          best = i;
          best_flags = f;
        }
      }
    }
    return best;
  }

  bool create_buf(size_t size, VkBufferUsageFlags usage, VkBuffer& buf, VkDeviceMemory& mem,
                  uint8_t** map, std::string& err, bool prefer_cached = false) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bci, nullptr, &buf) != VK_SUCCESS) {
      err = "vkCreateBuffer failed";
      return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t mt = ~0u;
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if (!(req.memoryTypeBits & (1u << i))) continue;
      const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
      if ((f & want) != want) continue;
      const bool cached = (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
      if (mt == ~0u || (prefer_cached ? cached : !cached)) {
        mt = i;
        if (cached == prefer_cached) break;
      }
    }
    if (mt == ~0u) {
      err = "no DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT memory type";
      return false;
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vkAllocateMemory(device, &mai, nullptr, &mem) != VK_SUCCESS) {
      std::string e = "vkAllocateMemory failed for " + std::to_string(size) + " bytes";
      err = e;
      return false;
    }
    if (vkBindBufferMemory(device, buf, mem, 0) != VK_SUCCESS) {
      err = "vkBindBufferMemory failed";
      return false;
    }
    void* p = nullptr;
    if (vkMapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
      err = "vkMapMemory failed";
      return false;
    }
    *map = static_cast<uint8_t*>(p);
    return true;
  }

  bool make_shader(const uint32_t* code, size_t bytes, VkPipeline& pipe, std::string& err) {
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = bytes;
    smci.pCode = code;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smci, nullptr, &mod) != VK_SUCCESS) {
      err = "vkCreateShaderModule failed";
      return false;
    }
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = mod;
    pci.stage.pName = "main";
    pci.layout = pl;
    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe) != VK_SUCCESS) {
      err = "vkCreateComputePipelines failed";
      return false;
    }
    // Pipeline keeps the shader module alive; the module can be destroyed now.
    vkDestroyShaderModule(device, mod, nullptr);
    return true;
  }

  struct DSKey {
    uint32_t pay_chunk, al_chunk;
    VkBuffer aux_buf;
    bool operator==(const DSKey& o) const {
      return pay_chunk == o.pay_chunk && al_chunk == o.al_chunk && aux_buf == o.aux_buf;
    }
  };
  struct DSKeyHash {
    size_t operator()(const DSKey& k) const {
      uint64_t h = (uint64_t(k.pay_chunk) << 32) ^ uint64_t(k.al_chunk);
      h ^= reinterpret_cast<uintptr_t>(k.aux_buf) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return static_cast<size_t>(h);
    }
  };
  std::unordered_map<DSKey, VkDescriptorSet, DSKeyHash> set_cache;

  VkDescriptorSet make_set(uint32_t pay_chunk, VkBuffer aux_buf, uint32_t al_chunk, std::string& err) {
    DSKey key{pay_chunk, al_chunk, aux_buf};
    auto it = set_cache.find(key);
    if (it != set_cache.end()) return it->second;
    VkDescriptorSetLayout layouts[1] = {dsl};
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = layouts;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(device, &ai, &set) != VK_SUCCESS) {
      err = "vkAllocateDescriptorSets failed (pool exhausted)";
      return VK_NULL_HANDLE;
    }
    VkDescriptorBufferInfo bi[5];
    for (int i = 0; i < 5; ++i) {
      bi[i].offset = 0;
      bi[i].range = VK_WHOLE_SIZE;
    }
    bi[0].buffer = chunks[pay_chunk].buf;
    bi[1].buffer = aux_buf;
    bi[2].buffer = x_buf;
    bi[3].buffer = out_buf;
    bi[4].buffer = (al_chunk == ~0u) ? dummy_buf : chunks[al_chunk].buf;
    VkWriteDescriptorSet wr[5];
    for (int i = 0; i < 5; ++i) {
      wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      wr[i].dstSet = set;
      wr[i].dstBinding = static_cast<uint32_t>(i);
      wr[i].descriptorCount = 1;
      wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(device, 5, wr, 0, nullptr);
    set_cache.emplace(key, set);
    return set;
  }

  void record_hyb(VkDescriptorSet set, const PHyb& pc, uint32_t groups) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[3]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PHyb), &pc);
    vkCmdDispatch(cmd, groups, 1, 1);
  }

  void record(int pipe, VkDescriptorSet set, const PC& pc, uint32_t out_dim) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[pipe]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
    const uint32_t local = (pipe == 3) ? 128u : kLocalSize;
    uint32_t groups;
    if (pipe == 3) {
      groups = (out_dim / 32u) * (pc.in_dim / 576u);  // one workgroup per (32 rows, 576-col slice)
    } else {
      groups = (out_dim + local - 1) / local;
    }
    vkCmdDispatch(cmd, groups, 1, 1);
  }

  bool begin_batch(std::string& err) {
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) {
      err = "vkResetCommandBuffer failed";
      return false;
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
      err = "vkBeginCommandBuffer failed";
      return false;
    }
    return true;
  }

  bool end_batch(std::string& err) {
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
      err = "vkEndCommandBuffer failed";
      return false;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkResetFences(device, 1, &fence);
    if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) {
      err = "vkQueueSubmit failed";
      return false;
    }
    auto w0 = std::chrono::steady_clock::now();
    if (vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
      err = "vkWaitForFences failed";
      return false;
    }
    auto w1 = std::chrono::steady_clock::now();
    wait_ms += std::chrono::duration<double>(w1 - w0).count() * 1e3;
    ++batches;
    return true;
  }

  bool init(const FV51Weights& w, std::string& err, uint64_t& out_weight_bytes) {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "neutrino-linux";
    ai.pEngineName = "neutrino-linux";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
      err = "vkCreateInstance failed";
      return false;
    }
    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(instance, &ndev, nullptr);
    if (ndev == 0) {
      err = "no Vulkan physical devices";
      return false;
    }
    std::vector<VkPhysicalDevice> pds(ndev);
    vkEnumeratePhysicalDevices(instance, &ndev, pds.data());
    phys = pds[0];
    for (auto pd : pds) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(pd, &p);
      if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
        phys = pd;
        break;
      }
    }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    dev_name = props.deviceName;
    max_storage_range = props.limits.maxStorageBufferRange;
    VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &m3;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    max_alloc = m3.maxMemoryAllocationSize;

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    queue_family = ~0u;
    for (uint32_t i = 0; i < nq; ++i) {
      if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].queueCount > 0) {
        queue_family = i;
        break;
      }
    }
    if (queue_family == ~0u) {
      err = "no compute queue";
      return false;
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
      err = "vkCreateDevice failed";
      return false;
    }
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family;
    if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) {
      err = "vkCreateCommandPool failed";
      return false;
    }
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device, &cbai, &cmd) != VK_SUCCESS) {
      err = "vkAllocateCommandBuffers failed";
      return false;
    }
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) {
      err = "vkCreateFence failed";
      return false;
    }

    VkDescriptorSetLayoutBinding binds[5];
    std::memset(binds, 0, sizeof(binds));
    for (uint32_t i = 0; i < 5; ++i) {
      binds[i].binding = i;
      binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      binds[i].descriptorCount = 1;
      binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 5;
    dslci.pBindings = binds;
    if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl) != VK_SUCCESS) {
      err = "vkCreateDescriptorSetLayout failed";
      return false;
    }
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PHyb)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device, &plci, nullptr, &pl) != VK_SUCCESS) {
      err = "vkCreatePipelineLayout failed";
      return false;
    }
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096 * 5};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 4096;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool) != VK_SUCCESS) {
      err = "vkCreateDescriptorPool failed";
      return false;
    }
    if (!make_shader(kSpvNf4, sizeof(kSpvNf4), pipelines[0], err)) return false;
    if (!make_shader(kSpvNf5, sizeof(kSpvNf5), pipelines[1], err)) return false;
    if (!make_shader(kSpvNf3, sizeof(kSpvNf3), pipelines[2], err)) return false;
    if (!make_shader(kSpvHyb, sizeof(kSpvHyb), pipelines[3], err)) return false;

    // Scratch / LUT buffers. Unified memory: host-visible coherent DEVICE_LOCAL.
    uint8_t* p = nullptr;
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!create_buf(size_t(kXSizeFloats) * 4, usage, x_buf, x_mem, &p, err, false)) return false;
    x_map = reinterpret_cast<float*>(p);
    if (!create_buf(size_t(kOutSizeFloats) * 4, usage, out_buf, out_mem, &p, err, false)) return false;
    out_map = reinterpret_cast<float*>(p);
    if (!create_buf(64, usage, dummy_buf, dummy_mem, &p, err, false)) return false;
    // Half-precision LUTs: original codebook entries are fp16, so this is lossless.
    if (!create_buf(65536 * 4 * sizeof(uint16_t), usage, lut32_buf, lut32_mem, &p, err, false)) return false;
    lut32_map = reinterpret_cast<float*>(p);
    {
      auto* dst = reinterpret_cast<fp16_t*>(p);
      const float* src = w.hyb_lut32_f32();
      for (size_t i = 0; i < 65536 * 4; ++i) dst[i] = static_cast<fp16_t>(src[i]);
    }
    if (!create_buf(65536 * 4 * sizeof(uint16_t), usage, lut128k_buf, lut128k_mem, &p, err, false)) return false;
    lut128k_map = reinterpret_cast<float*>(p);
    {
      auto* dst = reinterpret_cast<fp16_t*>(p);
      const float* src = w.hyb_lut128k_f32();
      for (size_t i = 0; i < 65536 * 4; ++i) dst[i] = static_cast<fp16_t>(src[i]);
    }

    // Plan GPU weight chunks.
    struct Plan {
      const uint8_t* src;
      uint64_t nbytes;
      uint32_t chunk;
      uint32_t off;
      const void* key;
    };
    std::vector<Plan> plans;
    uint64_t cap = std::min<uint64_t>(1500000000ULL, max_storage_range - 65536ULL);
    if (max_alloc && cap > max_alloc - 65536ULL) cap = max_alloc - 65536ULL;
    if (cap < 64ULL * 1024 * 1024) {
      err = "Vulkan max allocation size too small for weight chunks";
      return false;
    }
    std::vector<uint64_t> used;
    auto add_tensor = [&](const char* name) -> bool {
      const TensorView* tv = w.find(name);
      if (!tv) {
        err = std::string("missing GPU tensor: ") + name;
        return false;
      }
      uint64_t off = used.empty() ? 0 : align_up(used.back(), 64);
      if (used.empty() || off + tv->nbytes > cap) {
        used.push_back(0);
        off = 0;
      }
      const uint32_t chunk = static_cast<uint32_t>(used.size() - 1);
      used.back() = off + tv->nbytes;
      Plan pl;
      pl.src = tv->ptr;
      pl.nbytes = tv->nbytes;
      pl.chunk = chunk;
      pl.off = static_cast<uint32_t>(off);
      pl.key = tv->ptr;
      plans.push_back(pl);
      return true;
    };
    char name[96];
    for (uint32_t L = 0; L < 24; ++L) {
      static const char* attn_kinds[] = {"q", "og", "rel", "k", "v", "o"};
      for (const char* kind : attn_kinds) {
        std::snprintf(name, sizeof(name), "L%02u.attn.%s.pay", L, kind);
        if (!add_tensor(name)) return false;
        std::snprintf(name, sizeof(name), "L%02u.attn.%s.sc", L, kind);
        if (!add_tensor(name)) return false;
      }
      static const char* moe_kinds[] = {"moe.gu_pay", "moe.gu_al", "moe.dn_pay", "moe.dn_al"};
      for (const char* kind : moe_kinds) {
        std::snprintf(name, sizeof(name), "L%02u.%s", L, kind);
        if (!add_tensor(name)) return false;
      }
    }
    static const char* head_kinds[] = {"head.t1_pay", "head.t1_sc", "head.t2_pay", "head.t2_sc",
                                       "head.t3_pay", "head.t3_al"};
    for (const char* kind : head_kinds) {
      if (!add_tensor(kind)) return false;
    }
    chunks.resize(used.size());
    VkDeviceSize total_bytes = 0;
    for (size_t i = 0; i < used.size(); ++i) {
      chunks[i].size = used[i];
      if (!create_buf(static_cast<size_t>(used[i]), usage, chunks[i].buf, chunks[i].mem,
                      &chunks[i].map, err, false)) {
        return false;
      }
      total_bytes += used[i];
    }
    for (const auto& pl : plans) {
      std::memcpy(chunks[pl.chunk].map + pl.off, pl.src, pl.nbytes);
      weight_bytes += pl.nbytes;
      spans[pl.key] = VulkanBackend::GpuSpan{pl.chunk, pl.off, pl.nbytes};
    }
    out_weight_bytes = weight_bytes;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s | %zu weight chunks %.2f GB uploaded, maxAlloc=%.2f GB",
                  dev_name.c_str(), chunks.size(), weight_bytes / 1e9, max_alloc / 1e9);
    info = buf;
    return true;
  }

  void destroy() {
    if (device != VK_NULL_HANDLE) {
      vkDeviceWaitIdle(device);
      for (auto& c : chunks) {
        if (c.buf) vkDestroyBuffer(device, c.buf, nullptr);
        if (c.mem) vkFreeMemory(device, c.mem, nullptr);
      }
      chunks.clear();
      auto del = [&](VkBuffer b, VkDeviceMemory m) {
        if (b) vkDestroyBuffer(device, b, nullptr);
        if (m) vkFreeMemory(device, m, nullptr);
      };
      del(x_buf, x_mem); del(out_buf, out_mem); del(dummy_buf, dummy_mem);
      del(lut32_buf, lut32_mem); del(lut128k_buf, lut128k_mem);
      for (auto& p : pipelines) if (p) vkDestroyPipeline(device, p, nullptr);
      if (pl) vkDestroyPipelineLayout(device, pl, nullptr);
      if (dsl) vkDestroyDescriptorSetLayout(device, dsl, nullptr);
      if (desc_pool) vkDestroyDescriptorPool(device, desc_pool, nullptr);
      if (fence) vkDestroyFence(device, fence, nullptr);
      if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
    instance = VK_NULL_HANDLE;
    device = VK_NULL_HANDLE;
    x_buf = out_buf = dummy_buf = lut32_buf = lut128k_buf = VK_NULL_HANDLE;
    x_mem = out_mem = dummy_mem = lut32_mem = lut128k_mem = VK_NULL_HANDLE;
    x_map = out_map = lut32_map = lut128k_map = nullptr;
    pl = VK_NULL_HANDLE;
    dsl = VK_NULL_HANDLE;
    desc_pool = VK_NULL_HANDLE;
    fence = VK_NULL_HANDLE;
    cmd_pool = VK_NULL_HANDLE;
    std::memset(pipelines, 0, sizeof(pipelines));
  }
};

VulkanBackend::VulkanBackend() = default;
VulkanBackend::~VulkanBackend() { shutdown(); }

void VulkanBackend::shutdown() {
  if (impl_) {
    impl_->destroy();
    delete impl_;
    impl_ = nullptr;
  }
  spans_.clear();
  out_map_ = nullptr;
  ok_ = false;
  weight_bytes_ = 0;
}

const VulkanBackend::GpuSpan* VulkanBackend::span_of(const void* host_ptr, std::string& err) const {
  auto it = spans_.find(host_ptr);
  if (it == spans_.end()) {
    err = "tensor pointer not uploaded to Vulkan";
    return nullptr;
  }
  return &it->second;
}

bool VulkanBackend::init(const FV51Weights& w, std::string& err) {
  shutdown();
  impl_ = new Impl();
  uint64_t wb = 0;
  if (!impl_->init(w, err, wb)) {
    shutdown();
    return false;
  }
  spans_ = std::move(impl_->spans);
  weight_bytes_ = wb;
  info_ = impl_->info;
  out_map_ = impl_->out_map;
  ok_ = true;
  return true;
}

bool VulkanBackend::attn_projections(const LayerWeights& lw, const float* x_all, uint32_t n_channels,
                                    uint32_t xch_k, uint32_t xch_v,
                                    float* q_raw, float* og_raw, float* rel_raw,
                                    float* k_raw, float* v_raw, std::string& err) {
  if (!ok_) { err = "vulkan backend not initialized"; return false; }
  const GpuSpan* sq = span_of(lw.q_pay, err); if (!sq) return false;
  const GpuSpan* sqs = span_of(lw.q_sc, err); if (!sqs) return false;
  const GpuSpan* sog = span_of(lw.og_pay, err); if (!sog) return false;
  const GpuSpan* sogs = span_of(lw.og_sc, err); if (!sogs) return false;
  const GpuSpan* srel = span_of(lw.rel_pay, err); if (!srel) return false;
  const GpuSpan* srels = span_of(lw.rel_sc, err); if (!srels) return false;
  const GpuSpan* sk = span_of(lw.k_pay, err); if (!sk) return false;
  const GpuSpan* sks = span_of(lw.k_sc, err); if (!sks) return false;
  const GpuSpan* sv = span_of(lw.v_pay, err); if (!sv) return false;
  const GpuSpan* svs = span_of(lw.v_sc, err); if (!svs) return false;
  Impl& im = *impl_;
  std::memcpy(im.x_map, x_all, size_t(n_channels) * 2304 * sizeof(float));
  if (!im.begin_batch(err)) return false;
  auto one = [&](int pipe, const GpuSpan& pay, const GpuSpan& sc, uint32_t xoff_f, uint32_t ooff_f,
                 uint32_t od, uint32_t id) {
    VkDescriptorSet set = im.make_set(pay.chunk, im.chunks[sc.chunk].buf, ~0u, err);
    if (!set) return false;
    PC pc{pay.off, sc.off, xoff_f * 4u, ooff_f * 4u, 0u, od, id, 0u};
    im.record(pipe, set, pc, od);
    return true;
  };
  constexpr uint32_t q_o = 0, og_o = 3072, rel_o = 6144, k_o = 6528, v_o = 7552;
  if (!one(0, *sq, *sqs, 0, q_o, 3072, 2304)) return false;
  if (!one(0, *sog, *sogs, 0, og_o, 3072, 2304)) return false;
  if (!one(0, *srel, *srels, 0, rel_o, 384, 2304)) return false;
  const int kpipe = lw.kv_is_nf5 ? 1 : 0;
  if (!one(kpipe, *sk, *sks, xch_k * 2304u, k_o, 1024, 2304)) return false;
  if (!one(kpipe, *sv, *svs, xch_v * 2304u, v_o, 1024, 2304)) return false;
  if (!im.end_batch(err)) { wait_ms_total_ = im.wait_ms; batch_count_ = im.batches; return false; }
  wait_ms_total_ = im.wait_ms; batch_count_ = im.batches;
  std::memcpy(q_raw, im.out_map + q_o, 3072 * sizeof(float));
  std::memcpy(og_raw, im.out_map + og_o, 3072 * sizeof(float));
  std::memcpy(rel_raw, im.out_map + rel_o, 384 * sizeof(float));
  std::memcpy(k_raw, im.out_map + k_o, 1024 * sizeof(float));
  std::memcpy(v_raw, im.out_map + v_o, 1024 * sizeof(float));
  return true;
}

bool VulkanBackend::oproj(const LayerWeights& lw, const float* o_rot, float* o_raw, std::string& err) {
  if (!ok_) { err = "vulkan backend not initialized"; return false; }
  const GpuSpan* sp = span_of(lw.o_pay, err); if (!sp) return false;
  const GpuSpan* ss = span_of(lw.o_sc, err); if (!ss) return false;
  Impl& im = *impl_;
  std::memcpy(im.x_map, o_rot, 3072 * sizeof(float));
  if (!im.begin_batch(err)) return false;
  VkDescriptorSet set = im.make_set(sp->chunk, im.chunks[ss->chunk].buf, ~0u, err);
  if (!set) return false;
  PC pc{sp->off, ss->off, 0u, 0u, 0u, 2304, 3072, 0u};
  im.record(0, set, pc, 2304);
  if (!im.end_batch(err)) { wait_ms_total_ = im.wait_ms; batch_count_ = im.batches; return false; }
  wait_ms_total_ = im.wait_ms; batch_count_ = im.batches;
  std::memcpy(o_raw, im.out_map, 2304 * sizeof(float));
  return true;
}

bool VulkanBackend::moe_gu(const LayerWeights& lw, const float* x_rot, const uint32_t* experts,
                           const uint32_t* r_gu, const uint32_t* off_gu, std::string& err) {
  if (!ok_) { err = "vulkan backend not initialized"; return false; }
  const GpuSpan* sp = span_of(lw.moe_gu_pay, err); if (!sp) return false;
  const GpuSpan* sa = span_of(lw.moe_gu_al, err); if (!sa) return false;
  Impl& im = *impl_;
  std::memcpy(im.x_map, x_rot, 2304 * sizeof(float));
  if (!im.begin_batch(err)) return false;
  {
    VkDescriptorSet set = im.make_set(sp->chunk, im.lut32_buf, sa->chunk, err);
    if (!set) return false;
    PHyb pc{};
    pc.pay_off = sp->off; pc.x_off = 0; pc.out_off = 0; pc.out_dim = 2304; pc.in_dim = 2304;
    pc.ex_count = 8; pc.x_stride = 0; pc.reserved = 0;
    uint64_t max_pay = sp->off, max_al = sa->off;
    for (uint32_t k = 0; k < 8; ++k) {
      pc.er[k] = r_gu[k];
      pc.eoff[k] = off_gu[k];
      pc.eal[k] = static_cast<uint32_t>(sa->off + uint64_t(experts[k]) * 2304u * 2u);
      max_pay = std::max<uint64_t>(max_pay, uint64_t(sp->off) + off_gu[k]);
      max_al = std::max<uint64_t>(max_al, pc.eal[k]);
    }
    if (max_pay > 0xffffffffULL || max_al > 0xffffffffULL) { err = "weight offset overflow"; return false; }
    const uint32_t groups = 8u * (2304u / 32u) * (2304u / 576u);
    im.record_hyb(set, pc, groups);
  }
  bool ok = im.end_batch(err);
  wait_ms_total_ = im.wait_ms; batch_count_ = im.batches;
  return ok;
}

bool VulkanBackend::moe_dn(const LayerWeights& lw, const float* dn_rot8, const uint32_t* experts,
                           const uint32_t* r_dn, const uint32_t* off_dn, std::string& err) {
  if (!ok_) { err = "vulkan backend not initialized"; return false; }
  const GpuSpan* sp = span_of(lw.moe_dn_pay, err); if (!sp) return false;
  const GpuSpan* sa = span_of(lw.moe_dn_al, err); if (!sa) return false;
  Impl& im = *impl_;
  std::memcpy(im.x_map, dn_rot8, size_t(8) * 1152 * sizeof(float));
  if (!im.begin_batch(err)) return false;
  {
    VkDescriptorSet set = im.make_set(sp->chunk, im.lut32_buf, sa->chunk, err);
    if (!set) return false;
    PHyb pc{};
    pc.pay_off = sp->off; pc.x_off = 0; pc.out_off = 0; pc.out_dim = 2304; pc.in_dim = 1152;
    pc.ex_count = 8; pc.x_stride = 1152u * 4u; pc.reserved = 0;
    uint64_t max_pay = sp->off, max_al = sa->off;
    for (uint32_t k = 0; k < 8; ++k) {
      pc.er[k] = r_dn[k];
      pc.eoff[k] = off_dn[k];
      pc.eal[k] = static_cast<uint32_t>(sa->off + uint64_t(experts[k]) * 2304u * 2u);
      max_pay = std::max<uint64_t>(max_pay, uint64_t(sp->off) + off_dn[k]);
      max_al = std::max<uint64_t>(max_al, pc.eal[k]);
    }
    if (max_pay > 0xffffffffULL || max_al > 0xffffffffULL) { err = "weight offset overflow"; return false; }
    const uint32_t groups = 8u * (2304u / 32u) * (1152u / 576u);
    im.record_hyb(set, pc, groups);
  }
  bool ok = im.end_batch(err);
  wait_ms_total_ = im.wait_ms; batch_count_ = im.batches;
  return ok;
}

bool VulkanBackend::lm_head_raw(const FV51Weights& w, const float* xr, std::string& err) {
  if (!ok_) { err = "vulkan backend not initialized"; return false; }
  const HeadWeights& h = w.head();
  const GpuSpan* sp1 = span_of(h.t1_pay, err); if (!sp1) return false;
  const GpuSpan* ss1 = span_of(h.t1_sc, err); if (!ss1) return false;
  const GpuSpan* sp2 = span_of(h.t2_pay, err); if (!sp2) return false;
  const GpuSpan* ss2 = span_of(h.t2_sc, err); if (!ss2) return false;
  const GpuSpan* sp3 = span_of(h.t3_pay, err); if (!sp3) return false;
  const GpuSpan* sa3 = span_of(h.t3_al, err); if (!sa3) return false;
  Impl& im = *impl_;
  std::memcpy(im.x_map, xr, 2304 * sizeof(float));
  if (!im.begin_batch(err)) return false;
  {
    VkDescriptorSet set = im.make_set(sp1->chunk, im.chunks[ss1->chunk].buf, ~0u, err);
    if (!set) return false;
    PC pc{sp1->off, ss1->off, 0u, 0u, 0u, 32768, 2304, 0u};
    im.record(0, set, pc, 32768);
  }
  {
    VkDescriptorSet set = im.make_set(sp2->chunk, im.chunks[ss2->chunk].buf, ~0u, err);
    if (!set) return false;
    PC pc{sp2->off, ss2->off, 0u, 32768u * 4u, 0u, 65536, 2304, 0u};
    im.record(2, set, pc, 65536);
  }
  {
    VkDescriptorSet set = im.make_set(sp3->chunk, im.lut128k_buf, sa3->chunk, err);
    if (!set) return false;
    PHyb pc{};
    pc.pay_off = sp3->off; pc.x_off = 0; pc.out_off = 98304u * 4u; pc.out_dim = 101696; pc.in_dim = 2304;
    pc.ex_count = 1; pc.x_stride = 0; pc.reserved = 0;
    pc.er[0] = 8; pc.eoff[0] = 0; pc.eal[0] = sa3->off;
    const uint32_t groups = (101696u / 32u) * (2304u / 576u);
    im.record_hyb(set, pc, groups);
  }
  bool ok = im.end_batch(err);
  wait_ms_total_ = im.wait_ms; batch_count_ = im.batches;
  return ok;
}

}  // namespace n2
