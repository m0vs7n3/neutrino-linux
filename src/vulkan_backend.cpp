#include "vulkan_backend.hpp"
#include <cmath>
#include <thread>
#include "kernels_cpu.hpp"


#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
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
const uint32_t kSpvHyb32_4[] =
#include "matvec_hyb32_r4.inc"
    ;
const uint32_t kSpvHyb32_5[] =
#include "matvec_hyb32_r5.inc"
    ;
const uint32_t kSpvHyb32_6[] =
#include "matvec_hyb32_r6.inc"
    ;
const uint32_t kSpvHyb32_7[] =
#include "matvec_hyb32_r7.inc"
    ;
const uint32_t kSpvHyb32_8[] =
#include "matvec_hyb32_r8.inc"
    ;

const uint32_t kSpvGAttnChunk[] =
#include "g_attn_chunk.inc"
    ;
const uint32_t kSpvGAttnMerge[] =
#include "g_attn_merge.inc"
    ;
const uint32_t kSpvGBlockAttnRes[] =
#include "g_block_attn_res.inc"
    ;
const uint32_t kSpvGCopy[] =
#include "g_copy.inc"
    ;
const uint32_t kSpvGEoraAdd[] =
#include "g_eora_add.inc"
    ;
const uint32_t kSpvGHeadT0[] =
#include "g_head_t0.inc"
    ;
const uint32_t kSpvGHeadT3[] =
#include "g_head_t3.inc"
    ;
const uint32_t kSpvGHybMulti[] =
#include "g_hyb_multi.inc"
    ;
const uint32_t kSpvGKvSconvStore[] =
#include "g_kv_sconv_store.inc"
    ;
const uint32_t kSpvGLoraB[] =
#include "g_lora_b.inc"
    ;
const uint32_t kSpvGMatvecNf3[] =
#include "g_matvec_nf3.inc"
    ;
const uint32_t kSpvGMatvecNf4[] =
#include "g_matvec_nf4.inc"
    ;
const uint32_t kSpvGMatvecNf5[] =
#include "g_matvec_nf5.inc"
    ;
const uint32_t kSpvGMessageGateDown[] =
#include "g_message_gate_down.inc"
    ;
const uint32_t kSpvGMessageGateUp[] =
#include "g_message_gate_up.inc"
    ;
const uint32_t kSpvGOh8q3[] =
#include "g_o_h8q3.inc"
    ;
const uint32_t kSpvGOprojSconv[] =
#include "g_oproj_sconv.inc"
    ;
const uint32_t kSpvGQkvPrepHeads[] =
#include "g_qkv_prep_heads.inc"
    ;
const uint32_t kSpvGR51[] =
#include "g_r51.inc"
    ;
const uint32_t kSpvGReduceSconvResid[] =
#include "g_reduce_sconv_resid.inc"
    ;
const uint32_t kSpvGRelBias[] =
#include "g_rel_bias.inc"
    ;
const uint32_t kSpvGRmsnorm[] =
#include "g_rmsnorm.inc"
    ;
const uint32_t kSpvGRouterScores[] =
#include "g_router_scores.inc"
    ;
const uint32_t kSpvGRouterTop8[] =
#include "g_router_top8.inc"
    ;
const uint32_t kSpvGSwigluR51Dn[] =
#include "g_swiglu_r51_dn.inc"
    ;

const uint32_t kSpvGAttnPrep[] =
#include "g_attn_prep.inc"
    ;
const uint32_t kSpvGBlockMgRot[] =
#include "g_block_mg_rot.inc"
    ;
const uint32_t kSpvGOprojFused[] =
#include "g_oproj_fused.inc"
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
  VkPipelineCache pipe_cache = VK_NULL_HANDLE;
  bool device_lost = false;
  VkShaderModule modules[9] = {};
  VkPipeline pipelines[9] = {};

  struct Chunk {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t* map = nullptr;
    size_t size = 0;
  };
  std::vector<Chunk> chunks;
  VkBuffer x_buf = VK_NULL_HANDLE, out_buf = VK_NULL_HANDLE, dummy_buf = VK_NULL_HANDLE;
  VkBuffer lut32_buf = VK_NULL_HANDLE, lut128k_buf = VK_NULL_HANDLE, cb32_buf = VK_NULL_HANDLE, hlut_buf = VK_NULL_HANDLE;
  VkDeviceMemory x_mem = VK_NULL_HANDLE, out_mem = VK_NULL_HANDLE, dummy_mem = VK_NULL_HANDLE;
  VkDeviceMemory lut32_mem = VK_NULL_HANDLE, lut128k_mem = VK_NULL_HANDLE, cb32_mem = VK_NULL_HANDLE, hlut_mem = VK_NULL_HANDLE;
  float* x_map = nullptr;
  float* out_map = nullptr;
  float* lut32_map = nullptr;
  float* lut128k_map = nullptr;
  uint32_t mem_type = ~0u;
  uint64_t max_alloc = 0;
  uint64_t max_storage_range = 0;
  bool graph_features_ok = false;
  std::string dev_name;
  std::string info;
  uint64_t weight_bytes = 0;
  double wait_ms = 0.0;
  uint64_t batches = 0;
  int repeat = 1;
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
    if (vkCreateComputePipelines(device, pipe_cache, 1, &pci, nullptr, &pipe) != VK_SUCCESS) {
      vkDestroyShaderModule(device, mod, nullptr);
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
    VkDescriptorBufferInfo bi[6];
    for (int i = 0; i < 6; ++i) {
      bi[i].offset = 0;
      bi[i].range = VK_WHOLE_SIZE;
    }
    bi[0].buffer = chunks[pay_chunk].buf;
    bi[1].buffer = aux_buf;
    bi[2].buffer = x_buf;
    bi[3].buffer = out_buf;
    bi[4].buffer = (al_chunk == ~0u) ? dummy_buf : chunks[al_chunk].buf;
    bi[5].buffer = hlut_buf;
    VkWriteDescriptorSet wr[6];
    for (int i = 0; i < 6; ++i) {
      wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      wr[i].dstSet = set;
      wr[i].dstBinding = static_cast<uint32_t>(i);
      wr[i].descriptorCount = 1;
      wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(device, 6, wr, 0, nullptr);
    set_cache.emplace(key, set);
    return set;
  }

  void record_hyb32(int r, VkDescriptorSet set, const PHyb& pc, uint32_t groups) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[4 + (r - 4)]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PHyb), &pc);
    for (int rr = 0; rr < repeat; ++rr) vkCmdDispatch(cmd, groups, 1, 1);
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

  bool wait_for_fence(VkFence f, bool spin, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    if (spin) {
      // Busy spin for the whole token: on this unified-memory GPU,
      // vkWaitForFences adds roughly 20-40 ms of wakeup latency per step.
      uint32_t spins = 0;
      for (;;) {
        const VkResult st = vkGetFenceStatus(device, f);
        if (st == VK_SUCCESS) return true;
        if (st != VK_NOT_READY) {
          device_lost = true;
          err = (st == VK_ERROR_DEVICE_LOST)
                    ? "Vulkan device lost (Aurora GPU fault); reboot required"
                    : "vkGetFenceStatus failed";
          return false;
        }
        if ((++spins & 0x3ffffu) == 0u &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 120.0) {
          device_lost = true;
          err = "Vulkan fence timeout (GPU may be wedged; try rebooting if Vulkan device is lost)";
          return false;
        }
      }
    }
    const VkResult r = vkWaitForFences(device, 1, &f, VK_TRUE, 120000000000ULL);
    if (r == VK_TIMEOUT) {
      device_lost = true;
      err = "Vulkan fence timeout (GPU may be wedged; try rebooting if Vulkan device is lost)";
      return false;
    }
    if (r != VK_SUCCESS) {
      device_lost = true;
      err = (r == VK_ERROR_DEVICE_LOST)
                ? "Vulkan device lost (Aurora GPU fault); reboot required"
                : "vkWaitForFences failed";
      return false;
    }
    return true;
  }

  bool begin_batch(std::string& err) {
    if (device_lost) {
      err = "Vulkan device unusable after an earlier device error; recreate the engine or reboot";
      return false;
    }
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

  // Makes shader writes visible to the CPU. Waiting for the fence alone does not do that.
  static void host_barrier(VkCommandBuffer cb) {
    const VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                             VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }

  bool end_batch(std::string& err) {
    if (device_lost) {
      err = "Vulkan device unusable after an earlier device error; recreate the engine or reboot";
      return false;
    }
    host_barrier(cmd);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
      err = "vkEndCommandBuffer failed";
      return false;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (vkResetFences(device, 1, &fence) != VK_SUCCESS) {
      device_lost = true;
      err = "vkResetFences failed";
      return false;
    }
    const VkResult sr = vkQueueSubmit(queue, 1, &si, fence);
    if (sr != VK_SUCCESS) {
      device_lost = true;
      err = (sr == VK_ERROR_DEVICE_LOST) ? "Vulkan device lost (Aurora GPU fault); reboot required"
                                         : "vkQueueSubmit failed";
      return false;
    }
    const auto w0 = std::chrono::steady_clock::now();
    if (!wait_for_fence(fence, false, err)) return false;
    const auto w1 = std::chrono::steady_clock::now();
    wait_ms += std::chrono::duration<double>(w1 - w0).count() * 1e3;
    ++batches;
    return true;
  }

  bool init(const FV51Weights& w, std::string& err, uint64_t& out_weight_bytes, bool allow_software) {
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
    VkResult er = vkEnumeratePhysicalDevices(instance, &ndev, nullptr);
    if (er != VK_SUCCESS) {
      err = "vkEnumeratePhysicalDevices failed";
      return false;
    }
    if (ndev == 0) {
      err = "no Vulkan physical devices";
      return false;
    }
    std::vector<VkPhysicalDevice> pds(ndev);
    for (int attempt = 0; attempt < 4; ++attempt) {
      er = vkEnumeratePhysicalDevices(instance, &ndev, pds.data());
      if (er == VK_SUCCESS) { pds.resize(ndev); break; }
      if (er != VK_INCOMPLETE) {
        err = "vkEnumeratePhysicalDevices failed";
        return false;
      }
      pds.resize(ndev);
    }
    // Rank devices that can run the full graph first (integrated, discrete,
    // other), then backend-only devices, and software last. Skip devices that
    // lack a compute queue or unified memory so a usable GPU can still be used.
    int best_rank = std::numeric_limits<int>::max();
    VkPhysicalDeviceProperties props{};
    bool found = false;
    std::string software_name;
    std::string last_reject;
    for (auto pd : pds) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(pd, &p);
      const bool is_cpu = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
      if (is_cpu) software_name = p.deviceName;
      if (is_cpu && !allow_software) continue;

      uint32_t nq0 = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq0, nullptr);
      std::vector<VkQueueFamilyProperties> qf0(nq0);
      if (nq0) vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq0, qf0.data());
      bool compute = false;
      for (const auto& f : qf0)
        if ((f.queueFlags & VK_QUEUE_COMPUTE_BIT) && f.queueCount > 0) { compute = true; break; }
      if (!compute) { last_reject = "no compute queue"; continue; }

      VkPhysicalDeviceMemoryProperties mp;
      vkGetPhysicalDeviceMemoryProperties(pd, &mp);
      const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      bool unified = false;
      for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((mp.memoryTypes[i].propertyFlags & want) == want) { unified = true; break; }
      if (!unified) { last_reject = "no DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT memory"; continue; }

      VkPhysicalDevice16BitStorageFeatures have16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
      VkPhysicalDeviceShaderFloat16Int8Features havef16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
      have16.pNext = &havef16;
      VkPhysicalDeviceFeatures2 fq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
      fq.pNext = &have16;
      vkGetPhysicalDeviceFeatures2(pd, &fq);
      VkPhysicalDeviceSubgroupProperties subp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
      VkPhysicalDeviceProperties2 pp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      pp2.pNext = &subp;
      vkGetPhysicalDeviceProperties2(pd, &pp2);
      const VkPhysicalDeviceLimits& lim = pp2.properties.limits;
      const bool graphcap =
          have16.storageBuffer16BitAccess && havef16.shaderFloat16 &&
          subp.subgroupSize == 32u &&
          (subp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
          (subp.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
          lim.maxComputeSharedMemorySize >= 32768u &&
          lim.maxComputeWorkGroupInvocations >= 256u;
      const int base = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 0
                       : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1
                       : is_cpu                                               ? 10
                                                                              : 2;
      const int rank = base + (graphcap ? 0 : 16);
      if (rank < best_rank) {
        best_rank = rank;
        phys = pd;
        props = p;
        found = true;
      }
    }
    if (!found) {
      if (!software_name.empty() && !allow_software)
        err = "only a software Vulkan driver was found: " + software_name;
      else
        err = "no usable Vulkan device" + (last_reject.empty() ? std::string()
                                                               : " (" + last_reject + ")");
      return false;
    }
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
    VkPhysicalDevice16BitStorageFeatures have16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceShaderFloat16Int8Features havef16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    have16.pNext = &havef16;
    VkPhysicalDeviceFeatures2 f2q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2q.pNext = &have16;
    vkGetPhysicalDeviceFeatures2(phys, &f2q);
    graph_features_ok = have16.storageBuffer16BitAccess && havef16.shaderFloat16;
    VkPhysicalDevice16BitStorageFeatures en16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    en16.storageBuffer16BitAccess = have16.storageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
    en16.uniformAndStorageBuffer16BitAccess = have16.uniformAndStorageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceShaderFloat16Int8Features enf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    enf16.shaderFloat16 = havef16.shaderFloat16 ? VK_TRUE : VK_FALSE;
    enf16.pNext = nullptr;
    en16.pNext = &enf16;
    VkPhysicalDeviceFeatures2 f2e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2e.pNext = &en16;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2e;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
      err = "vkCreateDevice failed";
      return false;
    }
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    if (vkCreatePipelineCache(device, &pcci, nullptr, &pipe_cache) != VK_SUCCESS)
      pipe_cache = VK_NULL_HANDLE;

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

    VkDescriptorSetLayoutBinding binds[6];
    std::memset(binds, 0, sizeof(binds));
    for (uint32_t i = 0; i < 6; ++i) {
      binds[i].binding = i;
      binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      binds[i].descriptorCount = 1;
      binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 6;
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
    if (!make_shader(kSpvHyb32_4, sizeof(kSpvHyb32_4), pipelines[4], err)) return false;
    if (!make_shader(kSpvHyb32_5, sizeof(kSpvHyb32_5), pipelines[5], err)) return false;
    if (!make_shader(kSpvHyb32_6, sizeof(kSpvHyb32_6), pipelines[6], err)) return false;
    if (!make_shader(kSpvHyb32_7, sizeof(kSpvHyb32_7), pipelines[7], err)) return false;
    if (!make_shader(kSpvHyb32_8, sizeof(kSpvHyb32_8), pipelines[8], err)) return false;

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
    // Raw 4096-entry cb32 codebook (half4 = 8 bytes each, 32 KiB total).
    if (!create_buf(4096 * 4 * sizeof(uint16_t), usage, cb32_buf, cb32_mem, &p, err, false)) return false;
    {
      auto* dst = reinterpret_cast<fp16_t*>(p);
      const float* src = w.cb32_f32();
      for (size_t i = 0; i < 4096 * 4; ++i) dst[i] = static_cast<fp16_t>(src[i]);
    }
    // 16-bit code -> (12-bit cb32 index | 4 sign bits) lookup table.
    if (!create_buf(65536 * sizeof(uint32_t), usage, hlut_buf, hlut_mem, &p, err, false)) return false;
    {
      auto* dst = reinterpret_cast<uint32_t*>(p);
      for (uint32_t c = 0; c < 65536u; ++c) {
        uint16_t h = static_cast<uint16_t>(c ^ (c >> 8));
        h = static_cast<uint16_t>(h * 34997u);
        h = static_cast<uint16_t>(h ^ (h >> 7));
        h = static_cast<uint16_t>(h * 56109u);
        const uint16_t pp = static_cast<uint16_t>(h ^ (h >> 9));
        const uint32_t idx = (pp & 0x3FFu) | ((pp >> 14) << 10);
        const uint32_t signs = ((h >> 10) & 15u);
        dst[c] = idx | (signs << 12);
      }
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
    if (max_storage_range < 64ULL * 1024 * 1024) {
      err = "Vulkan maxStorageBufferRange too small (need >= 64 MiB)";
      return false;
    }
    uint64_t cap = std::min<uint64_t>(1500000000ULL, max_storage_range - 65536ULL);
    if (max_alloc < 64ULL * 1024 * 1024) {
      err = "Vulkan maxMemoryAllocationSize too small (need >= 64 MiB)";
      return false;
    }
    if (cap > max_alloc - 65536ULL) cap = max_alloc - 65536ULL;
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
      if (tv->nbytes > cap) {
        err = std::string("tensor too large for Vulkan storage buffer chunk: ") + name;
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

  struct GPC_Matvec { uint32_t pay_off, sc_off, x_off, out_off, out_dim, in_dim; };
  struct GPC_Rms { uint32_t x_off, w_off, out_off, dim, flags; float eps; };
  struct GPC_R51 { uint32_t x_off, sg_off, q_off, out_off; };
  struct GPC_BlockRes { uint32_t bs_off, partial_off, query_off, out_off, base_row, n_rows, n_q, dim; float eps; };
  struct GPC_HybMulti { uint32_t pay_off, x_off, out_off, out_dim, in_dim, meta_off, top_idx_off, x_stride, flags, al_base, n_exp, unused; };
  struct GPC_HeadT0 { uint32_t w_off, xn_off, out_off, rows; };
  struct GPC_QkvPrep { uint32_t q_raw_off, rel_raw_off, qscale_off, rscale_off, sinkw_off, xnorm_off, q_ready_off, rel_ready_off, sink_off, pos, flags; };
  struct GPC_RelBias { uint32_t rel_ready_off, rel_proj_off, rel_bias_off, pos; };
  struct GPC_KvStore { uint32_t k_raw_off, v_raw_off, xnorm1_off, xnorm2_off, k_w_off, v_w_off, k_sw_off, k_wp_off, v_sw_off, v_wp_off, k_state_idx, v_state_idx, cache_base_half, cache_cap, pos, flags; };
  struct GPC_AttnChunk { uint32_t q_ready_off, rel_bias_off, part_o_off, part_m_off, part_l_off, kv_base_half, cache_cap, pos, max_chunks, is_local, is_compressed; };
  struct GPC_AttnMerge { uint32_t part_o_off, part_m_off, part_l_off, sink_off, og_raw_off, sg_o_in_off, o_unrot_off, o_mid_off, max_chunks, num_chunks, is_compressed; };
  struct GPC_OH8Q3 { uint32_t o_mid_off, q3_off, o_rot_off; };
  struct GPC_LoraB { uint32_t b_off, x_off, u_off, rank, dim, flags; };
  struct GPC_EoraAdd { uint32_t a_off, u_off, out_off, out_dim, rank; };
  struct GPC_OprojSconv { uint32_t o_raw_off, a_off, u_off, w_off, state_idx, partial_off, bs_off, bs_slot, has_eora, dim; };
  struct GPC_MgDown { uint32_t h_off, msg_off, dn_off, z_off, dim, rank; float eps; };
  struct GPC_MgUp { uint32_t h_off, msg_off, z_off, fg_off, mg_off, out_off, dim, rank; };
  struct GPC_Router { uint32_t w_off, xnorm_off, scores_off, bias_off, layer; };
  struct GPC_Top8 { uint32_t scores_off, top_idx_off, top_w_off; };
  struct GPC_Swiglu { uint32_t gu_off, sg_off, q_off, out_off; };
  struct GPC_Reduce { uint32_t dn_off, topw_off, w_off, state_idx, partial_off, dim; };
  struct GPC_Copy { uint32_t src_off, dst_off, nbytes; };
  struct GPC_AttnPrep {
    uint32_t q_raw_off, rel_raw_off, qscale_off, rscale_off, sinkw_off, xnorm_off;
    uint32_t q_ready_off, rel_ready_off, rel_bias_off, rel_proj_off, sink_off, pos, flags;
    uint32_t eora_a_off, eora_u_off, has_eora;
    uint32_t k_raw_off, v_raw_off, xnorm1_off, xnorm2_off;
    uint32_t k_w_off, v_w_off, k_sw_off, k_wp_off, v_sw_off, v_wp_off;
    uint32_t k_state_idx, v_state_idx, cache_base_half, cache_cap;
  };
  struct GPC_OprojFused {
    uint32_t pay_off, sc_off, x_off, a_off, u_off, w_off, state_idx, partial_off, bs_off;
    uint32_t bs_slot, has_eora, out_dim, in_dim;
  };
  struct GPC_BlockMgRot {
    uint32_t bs_off, partial_off, query_off, base_row, n_rows, is_phys0;
    uint32_t has_mg, msg_base_off;
    uint32_t mg_down0, mg_down1, mg_down2, mg_forget0, mg_forget1, mg_forget2, mg_msg0, mg_msg1, mg_msg2;
    uint32_t ln_w0, ln_w1, ln_w2, sg_off, q_off, xnorm_off, xrot_off;
    uint32_t flags, router_w_off, router_bias_off, router_scores_off, top_idx_off, top_w_off;
    float eps;
  };

  enum GPipe {
    GP_RMS, GP_R51, GP_BLOCKRES, GP_MAT4, GP_MAT5, GP_MAT3, GP_HYB, GP_HEAD3, GP_HEAD0,
    GP_QKVPREP, GP_RELBIAS, GP_KVSTORE, GP_ATTNCHUNK, GP_ATTNMERGE, GP_OH8Q3, GP_LORA,
    GP_EORAADD, GP_OPROJSCONV, GP_MGDOWN, GP_MGUP, GP_ROUTER, GP_TOP8, GP_SWIGLU, GP_REDUCE,
    GP_COPY, GP_ATTNPREP, GP_BLOCKMGROT, GP_OPROJFUSED, GP_COUNT
  };

  struct GSpan { uint32_t chunk = 0, off = 0; };

  struct LayerOff {
    uint32_t input_ln = 0, q_input_ln = 0, k_input_ln = 0, v_input_ln = 0, post_attn_ln = 0;
    uint32_t sg_attn_in = 0, sg_o_in = 0, sg_gu = 0, sg_dn = 0;
    uint32_t Q_attn_in = 0, Q_o_in = 0, Q_gu = 0, Q_dn = 0;
    uint32_t attn_in_query = 0, mlp_in_query = 0;
    uint32_t q_norm_scale = 0, rel_norm_scale = 0, rel_proj = 0, sink_proj = 0;
    uint32_t k_sconv_w = 0, v_sconv_w = 0, k_sconv_sw = 0, v_sconv_sw = 0;
    uint32_t k_sconv_wp = 0, v_sconv_wp = 0, post_attn_sconv_w = 0, post_mlp_sconv_w = 0;
    uint32_t q_eora_A = 0, q_eora_B = 0, o_eora_A = 0, o_eora_B = 0;
    uint32_t mg_down[4] = {}, mg_forget[4] = {}, mg_msg[4] = {};
    uint32_t router_w = 0, router_bias = 0, moe_gu_al = 0, moe_dn_al = 0;
    uint32_t q_sc = 0, og_sc = 0, rel_sc = 0, k_sc = 0, v_sc = 0, o_sc = 0, moe_meta = 0;
    GSpan sp_q, sp_og, sp_rel, sp_k, sp_v, sp_o, sp_gu, sp_dn;
  };

  struct Graph {
    Impl* im = nullptr;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkPipeline pipes[GP_COUNT] = {};
    std::vector<VkDescriptorSet> sets;
    VkBuffer s_buf = VK_NULL_HANDLE, kv_buf = VK_NULL_HANDLE, st_buf = VK_NULL_HANDLE;
    VkDeviceMemory s_mem = VK_NULL_HANDLE, kv_mem = VK_NULL_HANDLE, st_mem = VK_NULL_HANDLE;
    uint8_t* s_map = nullptr;
    uint8_t* kv_map = nullptr;
    float* st_map = nullptr;
    std::vector<float> saved_st;
    std::vector<uint8_t> saved_local_kv;
    uint64_t s_size = 0, kv_size = 0, st_size = 0;
    uint32_t max_seq = 0, max_chunks = 0;
    uint32_t pkv_half[48] = {}, pcap[48] = {}, pstate[48] = {};
    bool plocal[48] = {};
    LayerOff lo[24];
    GSpan sp_head_t1, sp_head_t2, sp_head_t3;
    uint32_t o_msg_query = 0, o_cb32 = 64, o_cb128 = 32896;
    uint32_t o_partial = 0, o_bs = 0, o_msgs = 0, o_preloop = 0, o_hin = 0, o_hqkv = 0;
    uint32_t o_xnorm = 0, o_xrot = 0, o_qraw = 0, o_ograw = 0, o_relraw = 0, o_kraw = 0, o_vraw = 0;
    uint32_t o_qready = 0, o_relready = 0, o_relbias = 0, o_sink = 0, o_kout = 0, o_vout = 0;
    uint32_t o_parto = 0, o_partm = 0, o_partl = 0, o_ounrot = 0, o_omid = 0, o_orot = 0, o_oraw = 0;
    uint32_t o_hmlp = 0, o_mgtmp = 0, o_mlpxnorm = 0, o_mlpxrot = 0, o_router_scores = 0;
    uint32_t o_topidx = 0, o_topw = 0, o_z = 0, o_uq = 0, o_uo = 0;
    uint32_t o_gu = 0, o_dnrot = 0, o_dnout = 0, o_headraw = 0;
    uint32_t o_head_final_norm = 0, o_head_final_query = 0, o_head_sg = 0, o_head_Q = 0;
    uint32_t o_head_t1_sc = 0, o_head_t2_sc = 0, o_head_t3_al = 0, o_head_t0w = 0;
    double last_ms = 0.0;
    bool nobar = false;
    bool hold_barrier = false;
    const int bench_skip = 0;
    const int bench_f = 0;
    bool compress_kv = true;

    static uint32_t slot_to_phys(uint32_t slot) {
      if (slot < 24) return slot;
      if (slot < 36) return slot - 24 + 6;
      return slot - 36 + 6;
    }

    VkPipeline make_pipe(const uint32_t* code, size_t bytes, std::string& err) {
      VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
      smci.codeSize = bytes;
      smci.pCode = code;
      VkShaderModule mod = VK_NULL_HANDLE;
      if (vkCreateShaderModule(im->device, &smci, nullptr, &mod) != VK_SUCCESS) {
        err = "graph vkCreateShaderModule failed";
        return VK_NULL_HANDLE;
      }
      VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
      pci.stage.module = mod;
      pci.stage.pName = "main";
      pci.layout = pl;
      VkPipeline pipe = VK_NULL_HANDLE;
      VkResult r = vkCreateComputePipelines(im->device, im->pipe_cache, 1, &pci, nullptr, &pipe);
      vkDestroyShaderModule(im->device, mod, nullptr);
      if (r != VK_SUCCESS) {
        err = "graph vkCreateComputePipelines failed";
        return VK_NULL_HANDLE;
      }
      return pipe;
    }

    GSpan span_of(const void* p, std::string& err) {
      auto it = im->spans.find(p);
      if (it == im->spans.end()) {
        err = "graph: tensor pointer not uploaded";
        return GSpan{0, 0};
      }
      return GSpan{it->second.chunk, it->second.off};
    }

    void disp(int pipe, int set_idx, const void* pc, uint32_t pcs, uint32_t gx, uint32_t gy = 1) {
      vkCmdBindPipeline(im->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[pipe]);
      VkDescriptorSet ds = sets[set_idx];
      vkCmdBindDescriptorSets(im->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
      vkCmdPushConstants(im->cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcs, pc);
      vkCmdDispatch(im->cmd, gx, gy, 1);
      if (hold_barrier) return;
      issue_barrier();
    }

    void issue_barrier() {
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(im->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void barrier() { issue_barrier(); }

    void disp_set(int pipe, int set_idx, const void* pc, uint32_t pcs, uint32_t gx, uint32_t gy = 1) {
      disp(pipe, set_idx, pc, pcs, gx, gy);
    }

    // Dispatch using the descriptor set whose weight chunk equals c.
    void disp_chunk(int pipe, GSpan sp, const void* pc, uint32_t pcs, uint32_t gx, uint32_t gy = 1) {
      disp(pipe, int(sp.chunk), pc, pcs, gx, gy);
    }

    void copy_scratch(uint32_t src, uint32_t dst, uint32_t nbytes) {
      GPC_Copy pc{src, dst, nbytes};
      disp(GP_COPY, 0, &pc, sizeof(pc), (nbytes + 1023u) / 1024u);
    }

    void matvec(int pipe, GSpan sp, uint32_t sc_off, uint32_t x_off, uint32_t out_off,
                uint32_t out_dim, uint32_t in_dim) {
      GPC_Matvec pc{sp.off, sc_off, x_off, out_off, out_dim, in_dim};
      disp_chunk(pipe, sp, &pc, sizeof(pc), (out_dim + 63u) / 64u);
    }

    bool init(Impl* owner, const FV51Weights& w, uint32_t ms, std::string& err) {
      im = owner;
      if (!im->graph_features_ok) {
        err = "Vulkan device lacks shaderFloat16/storageBuffer16BitAccess required by the full graph";
        return false;
      }
      if (ms < 2) { err = "max_seq must be >= 2"; return false; }
      if (ms > 1048576u) { err = "max_seq too large (limit 1048576)"; return false; }
      VkPhysicalDeviceSubgroupProperties subp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
      VkPhysicalDeviceProperties2 pp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      pp2.pNext = &subp;
      vkGetPhysicalDeviceProperties2(im->phys, &pp2);
      if (subp.subgroupSize != 32u ||
          (subp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0u ||
          (subp.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0u) {
        err = "full graph requires Vulkan compute subgroupSize 32 with subgroup arithmetic (got " +
              std::to_string(subp.subgroupSize) + ")";
        return false;
      }
      if (pp2.properties.limits.maxComputeSharedMemorySize < 32768u ||
          pp2.properties.limits.maxComputeWorkGroupInvocations < 256u) {
        err = "Vulkan device compute limits too small for the full graph (need 32 KiB shared, 256 invocations)";
        return false;
      }
      if (im->chunks.size() > 32) {
        err = "too many weight chunks for graph descriptor pool";
        return false;
      }
      if (const char* km = std::getenv("N2_KV_MODE")) {
        if (std::string(km) == "fp16") compress_kv = false;
      }
      max_seq = ms;
      max_chunks = (ms + 127u) / 128u;

      // Descriptor set layout: 0=weight chunk, 1=scratch, 2=KV, 3=state.
      VkDescriptorSetLayoutBinding binds[6];
      std::memset(binds, 0, sizeof(binds));
      for (uint32_t i = 0; i < 6; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      }
      VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
      dslci.bindingCount = 6;
      dslci.pBindings = binds;
      if (vkCreateDescriptorSetLayout(im->device, &dslci, nullptr, &dsl) != VK_SUCCESS) {
        err = "graph vkCreateDescriptorSetLayout failed";
        return false;
      }
      VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
      VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
      plci.setLayoutCount = 1;
      plci.pSetLayouts = &dsl;
      plci.pushConstantRangeCount = 1;
      plci.pPushConstantRanges = &pcr;
      if (vkCreatePipelineLayout(im->device, &plci, nullptr, &pl) != VK_SUCCESS) {
        err = "graph vkCreatePipelineLayout failed";
        return false;
      }
      VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 512};
      VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
      dpci.maxSets = 64;
      dpci.poolSizeCount = 1;
      dpci.pPoolSizes = &ps;
      if (vkCreateDescriptorPool(im->device, &dpci, nullptr, &pool) != VK_SUCCESS) {
        err = "graph vkCreateDescriptorPool failed";
        return false;
      }

      const uint32_t* codes[GP_COUNT] = {
        kSpvGRmsnorm, kSpvGR51, kSpvGBlockAttnRes, kSpvGMatvecNf4, kSpvGMatvecNf5,
        kSpvGMatvecNf3, kSpvGHybMulti, kSpvGHeadT3, kSpvGHeadT0, kSpvGQkvPrepHeads,
        kSpvGRelBias, kSpvGKvSconvStore, kSpvGAttnChunk, kSpvGAttnMerge, kSpvGOh8q3,
        kSpvGLoraB, kSpvGEoraAdd, kSpvGOprojSconv, kSpvGMessageGateDown, kSpvGMessageGateUp,
        kSpvGRouterScores, kSpvGRouterTop8, kSpvGSwigluR51Dn, kSpvGReduceSconvResid,
        kSpvGCopy, kSpvGAttnPrep, kSpvGBlockMgRot, kSpvGOprojFused};
      const size_t sizes[GP_COUNT] = {
        sizeof(kSpvGRmsnorm), sizeof(kSpvGR51), sizeof(kSpvGBlockAttnRes), sizeof(kSpvGMatvecNf4),
        sizeof(kSpvGMatvecNf5), sizeof(kSpvGMatvecNf3), sizeof(kSpvGHybMulti), sizeof(kSpvGHeadT3),
        sizeof(kSpvGHeadT0), sizeof(kSpvGQkvPrepHeads), sizeof(kSpvGRelBias), sizeof(kSpvGKvSconvStore),
        sizeof(kSpvGAttnChunk), sizeof(kSpvGAttnMerge), sizeof(kSpvGOh8q3), sizeof(kSpvGLoraB),
        sizeof(kSpvGEoraAdd), sizeof(kSpvGOprojSconv), sizeof(kSpvGMessageGateDown),
        sizeof(kSpvGMessageGateUp), sizeof(kSpvGRouterScores), sizeof(kSpvGRouterTop8),
        sizeof(kSpvGSwigluR51Dn), sizeof(kSpvGReduceSconvResid), sizeof(kSpvGCopy),
        sizeof(kSpvGAttnPrep), sizeof(kSpvGBlockMgRot), sizeof(kSpvGOprojFused)};
      for (int i = 0; i < GP_COUNT; ++i) {
        pipes[i] = make_pipe(codes[i], sizes[i], err);
        if (!pipes[i]) return false;
      }

      // ---------------------------------------------------------------
      // Scratch layout + small weight packing.
      // ---------------------------------------------------------------
      std::vector<uint8_t> stage;
      uint64_t cur = 196608ull;  // reserve 0..192KiB for cb32 at 64 and cb128 at 32896
      struct CopyRec { uint32_t off; const void* src; size_t bytes; };
      std::vector<CopyRec> copies;
      bool layout_ok = true;
      auto alloc_bytes = [&](size_t bytes, uint32_t align = 64) -> uint32_t {
        cur = (cur + align - 1ull) & ~(uint64_t(align) - 1ull);
        uint64_t r = cur;
        uint64_t nxt = cur + bytes;
        if (nxt > 0xF0000000ULL) { layout_ok = false; return 0; }
        cur = nxt;
        return static_cast<uint32_t>(r);
      };
      auto add_raw = [&](const void* ptr, size_t bytes, uint32_t align = 64) -> uint32_t {
        if (!ptr) return 0;
        uint32_t o = alloc_bytes(bytes, align);
        if (o) copies.push_back({o, ptr, bytes});
        return o;
      };
      auto add_f32 = [&](const float* ptr, size_t count) -> uint32_t {
        return add_raw(ptr, count * sizeof(float));
      };
      auto add_f16 = [&](const fp16_t* ptr, size_t count) -> uint32_t {
        return add_raw(ptr, count * sizeof(fp16_t));
      };

      // Fixed codebooks in the header region.
      const uint32_t cb32_off = o_cb32;
      const uint32_t cb128_off = o_cb128;
      copies.push_back({cb32_off, w.cb32_f32(), 4096u * 4u * sizeof(fp16_t)});
      copies.push_back({cb128_off, w.vocab_cb128k_f32(), 16384u * 4u * sizeof(fp16_t)});
      // Note: copy conversion to fp16 is done below; mark separately.
      copies.pop_back();
      copies.pop_back();

      o_msg_query = add_f32(w.message_input_query(), 48u * 2304u);
      const ModelConfig& cfg = w.cfg();
      const HeadWeights& hw = w.head();

      for (uint32_t L = 0; L < 24; ++L) {
        const LayerWeights& lw = w.layer(L);
        LayerOff& q = lo[L];
        q.input_ln = add_f32(lw.input_ln, 2304);
        q.q_input_ln = add_f32(lw.q_input_ln, 2304);
        q.k_input_ln = add_f32(lw.k_input_ln, 2304);
        q.v_input_ln = add_f32(lw.v_input_ln, 2304);
        q.post_attn_ln = add_f32(lw.post_attn_ln, 2304);
        q.sg_attn_in = add_f32(lw.sg_attn_in, 2304);
        q.sg_o_in = add_f32(lw.sg_o_in, 3072);
        q.sg_gu = add_f32(lw.sg_gu, 2304);
        q.sg_dn = add_f32(lw.sg_dn, 1152);
        q.Q_attn_in = add_f32(lw.Q_attn_in, 81);
        q.Q_o_in = add_f32(lw.Q_o_in, 9);
        q.Q_gu = add_f32(lw.Q_gu, 81);
        q.Q_dn = add_f32(lw.Q_dn, 81);
        q.attn_in_query = add_f32(lw.attn_in_query, lw.is_local ? 2304u : 3u * 2304u);
        q.mlp_in_query = add_f32(lw.mlp_in_query, 2304);
        q.q_norm_scale = add_f32(lw.q_norm_scale, 3072);
        q.rel_norm_scale = add_f32(lw.rel_norm_scale, 384);
        q.rel_proj = add_f32(lw.rel_proj, 16u * 1024u);
        q.sink_proj = add_f32(lw.sink_proj, 24u * 2304u);
        q.k_sconv_w = add_f32(lw.k_sconv_w, 4096);
        q.v_sconv_w = add_f32(lw.v_sconv_w, 4096);
        q.k_sconv_sw = add_f32(lw.k_sconv_sw, 4096);
        q.v_sconv_sw = add_f32(lw.v_sconv_sw, 4096);
        q.k_sconv_wp = add_f32(lw.k_sconv_wp, 32u * 2304u);
        q.v_sconv_wp = add_f32(lw.v_sconv_wp, 32u * 2304u);
        q.post_attn_sconv_w = add_f32(lw.post_attn_sconv_w, 2304u * 4u);
        q.post_mlp_sconv_w = add_f32(lw.post_mlp_sconv_w, 2304u * 4u);
        q.q_eora_A = add_f16(lw.q_eora_A, 3072u * 32u);
        q.q_eora_B = add_f16(lw.q_eora_B, 32u * 2304u);
        q.o_eora_A = add_f16(lw.o_eora_A, 2304u * 32u);
        q.o_eora_B = add_f16(lw.o_eora_B, 32u * 3072u);
        for (int c = 0; c < 4; ++c) {
          q.mg_down[c] = add_f16(lw.mg[c].down_proj, 64u * 4608u);
          q.mg_forget[c] = add_f16(lw.mg[c].forget_proj, 2304u * 64u);
          q.mg_msg[c] = add_f16(lw.mg[c].msg_proj, 2304u * 64u);
        }
        q.router_w = add_f16(lw.router_w, 128u * 2304u);
        q.router_bias = add_f32(lw.router_bias, 128);
        q.moe_gu_al = add_f16(lw.moe_gu_al, 128u * 2304u);
        q.moe_dn_al = add_f16(lw.moe_dn_al, 128u * 2304u);
        q.moe_meta = add_raw(lw.moe_meta, 128u * 4u * sizeof(uint32_t));
        q.q_sc = add_f16(lw.q_sc, 3072u * 18u);
        q.og_sc = add_f16(lw.og_sc, 3072u * 18u);
        q.rel_sc = add_f16(lw.rel_sc, 384u * 18u);
        const uint32_t kv_groups = lw.kv_is_nf5 ? 36u : 18u;
        q.k_sc = add_f16(lw.k_sc, 1024u * kv_groups);
        q.v_sc = add_f16(lw.v_sc, 1024u * kv_groups);
        q.o_sc = add_f16(lw.o_sc, 2304u * 24u);
        q.sp_q = span_of(lw.q_pay, err);
        q.sp_og = span_of(lw.og_pay, err);
        q.sp_rel = span_of(lw.rel_pay, err);
        q.sp_k = span_of(lw.k_pay, err);
        q.sp_v = span_of(lw.v_pay, err);
        q.sp_o = span_of(lw.o_pay, err);
        q.sp_gu = span_of(lw.moe_gu_pay, err);
        q.sp_dn = span_of(lw.moe_dn_pay, err);
        if (!err.empty()) return false;
      }

      o_head_final_norm = add_f32(hw.final_norm, 2304);
      o_head_final_query = add_f32(hw.final_query, 2304);
      o_head_sg = add_f32(hw.sg, 2304);
      o_head_Q = add_f32(hw.Q, 81);
      o_head_t1_sc = add_f16(hw.t1_sc, 32768u * 18u);
      o_head_t2_sc = add_f16(hw.t2_sc, 65536u * 18u);
      o_head_t3_al = add_f16(hw.t3_al, 101696u);
      o_head_t0w = add_f16(hw.t0_w, 58u * 2304u);
      sp_head_t1 = span_of(hw.t1_pay, err);
      sp_head_t2 = span_of(hw.t2_pay, err);
      sp_head_t3 = span_of(hw.t3_pay, err);
      if (!err.empty()) return false;

      // Activations.

      o_partial = alloc_bytes(2304u * 4u);
      o_bs = alloc_bytes(4u * 2304u * 4u);
      o_msgs = alloc_bytes(48u * 2304u * 4u);
      o_preloop = alloc_bytes(2304u * 4u);
      o_hin = alloc_bytes(3u * 2304u * 4u);
      o_hqkv = alloc_bytes(3u * 2304u * 4u);
      o_xnorm = alloc_bytes(3u * 2304u * 4u);
      o_xrot = alloc_bytes(3u * 2304u * 4u);
      o_qraw = alloc_bytes(3072u * 4u);
      o_ograw = alloc_bytes(3072u * 4u);
      o_relraw = alloc_bytes(384u * 4u);
      o_kraw = alloc_bytes(1024u * 4u);
      o_vraw = alloc_bytes(1024u * 4u);
      o_qready = alloc_bytes(3072u * 4u);
      o_relready = alloc_bytes(384u * 4u);
      o_relbias = alloc_bytes(24u * 1024u * 4u);
      o_sink = alloc_bytes(24u * 4u);
      o_kout = alloc_bytes(1024u * 4u);
      o_vout = alloc_bytes(1024u * 4u);
      o_parto = alloc_bytes(size_t(24u) * max_chunks * 128u * 4u);
      o_partm = alloc_bytes(size_t(24u) * max_chunks * 4u);
      o_partl = alloc_bytes(size_t(24u) * max_chunks * 4u);
      o_ounrot = alloc_bytes(3072u * 4u);
      o_omid = alloc_bytes(3072u * 4u);
      o_orot = alloc_bytes(3072u * 4u);
      o_oraw = alloc_bytes(2304u * 4u);
      o_hmlp = alloc_bytes(2304u * 4u);
      o_mgtmp = alloc_bytes(2304u * 4u);
      o_mlpxnorm = alloc_bytes(2304u * 4u);
      o_mlpxrot = alloc_bytes(2304u * 4u);
      o_router_scores = alloc_bytes(256u * 4u);
      o_topidx = alloc_bytes(8u * 4u);
      o_topw = alloc_bytes(8u * 4u);
      o_z = alloc_bytes(64u * 4u);
      o_uq = alloc_bytes(32u * 4u);
      o_uo = alloc_bytes(32u * 4u);
      o_gu = alloc_bytes(8u * 4u * 2304u * 4u);
      o_dnrot = alloc_bytes(8u * 1152u * 4u);
      o_dnout = alloc_bytes(8u * 2u * 2304u * 4u);
      o_headraw = alloc_bytes((98304u + 4u * 101696u + 58u) * 4u);
      if (!o_headraw || !layout_ok || cur > 0xF0000000ULL) {
        err = "graph scratch layout overflow or allocation failure";
        return false;
      }
      s_size = (uint64_t(cur) + 4095ull) & ~4095ull;
      if (s_size > im->max_storage_range || s_size > im->max_alloc) {
        err = "graph scratch size exceeds Vulkan buffer limits";
        return false;
      }

      // KV big buffer per pass: local passes store fp16 (1152 slots), global
      // passes store compact per-token quantized K4/V2 (800 bytes/token).
      uint64_t byte_cursor = 0;
      for (uint32_t s = 0; s < 48; ++s) {
        const uint32_t phys = slot_to_phys(s);
        const bool local = cfg.is_local(phys);
        const bool comp = !local && compress_kv;
        byte_cursor = (byte_cursor + 3ull) & ~3ull;
        pkv_half[s] = static_cast<uint32_t>(byte_cursor / 2ull);
        pcap[s] = local ? 1152u : max_seq;
        plocal[s] = local;
        pstate[s] = s * 19968u;
        byte_cursor += uint64_t(pcap[s]) * ((!local && comp) ? 800ull : 4096ull);
        if (byte_cursor > 0xFFFFFFFCull) {
          err = "KV layout exceeds 32-bit shader offsets (reduce max_seq)";
          return false;
        }
      }
      kv_size = byte_cursor;
      st_size = uint64_t(48u) * 19968u * sizeof(float);
      if (kv_size > im->max_storage_range || kv_size > im->max_alloc ||
          st_size > im->max_storage_range || st_size > im->max_alloc) {
        err = "graph KV/states size exceeds Vulkan buffer limits";
        return false;
      }

      VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      uint8_t* p = nullptr;
      if (!im->create_buf(static_cast<size_t>(s_size), usage, s_buf, s_mem, &p, err, false)) return false;
      s_map = p;
      std::memset(s_map, 0, static_cast<size_t>(s_size));
      for (const auto& c : copies) std::memcpy(s_map + c.off, c.src, c.bytes);
      {
        auto* dst32 = reinterpret_cast<fp16_t*>(s_map + cb32_off);
        const float* src32 = w.cb32_f32();
        for (size_t i = 0; i < 4096u * 4u; ++i) dst32[i] = static_cast<fp16_t>(src32[i]);
        auto* dst128 = reinterpret_cast<fp16_t*>(s_map + cb128_off);
        const float* src128 = w.vocab_cb128k_f32();
        for (size_t i = 0; i < 16384u * 4u; ++i) dst128[i] = static_cast<fp16_t>(src128[i]);
      }
      if (!im->create_buf(static_cast<size_t>(kv_size), usage, kv_buf, kv_mem, &p, err, false)) return false;
      kv_map = p;
      std::memset(kv_map, 0, static_cast<size_t>(kv_size));
      p = nullptr;
      if (!im->create_buf(static_cast<size_t>(st_size), usage, st_buf, st_mem, &p, err, false)) return false;
      st_map = reinterpret_cast<float*>(p);
      std::memset(st_map, 0, static_cast<size_t>(st_size));

      // Descriptor sets: one per weight chunk.
      VkDescriptorSetLayout layouts[1] = {dsl};
      VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      ai.descriptorPool = pool;
      ai.descriptorSetCount = 1;
      ai.pSetLayouts = layouts;
      sets.resize(im->chunks.size());
      for (size_t i = 0; i < im->chunks.size(); ++i) {
        if (vkAllocateDescriptorSets(im->device, &ai, &sets[i]) != VK_SUCCESS) {
          err = "graph vkAllocateDescriptorSets failed";
          return false;
        }
        VkDescriptorBufferInfo bi[6];
        bi[0] = {im->chunks[i].buf, 0, VK_WHOLE_SIZE};
        bi[1] = {s_buf, 0, VK_WHOLE_SIZE};
        bi[2] = {kv_buf, 0, VK_WHOLE_SIZE};
        bi[3] = {st_buf, 0, VK_WHOLE_SIZE};
        bi[4] = {kv_buf, 0, VK_WHOLE_SIZE};
        bi[5] = {s_buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet wr[6];
        for (int b = 0; b < 6; ++b) {
          wr[b] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
          wr[b].dstSet = sets[i];
          wr[b].dstBinding = static_cast<uint32_t>(b);
          wr[b].descriptorCount = 1;
          wr[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          wr[b].pBufferInfo = &bi[b];
        }
        vkUpdateDescriptorSets(im->device, 6, wr, 0, nullptr);
      }
      info = std::string("graph scratch ") + std::to_string(s_size / (1024 * 1024)) + " MiB, kv " +
             std::to_string(kv_size / (1024 * 1024)) + " MiB, states " +
             std::to_string(st_size / (1024 * 1024)) + " MiB, kv_mode=" +
             (compress_kv ? "k4v2-simplified" : "fp16");
      return true;
    }

    std::string info;

    void destroy(Impl* owner) {
      if (!owner || owner->device == VK_NULL_HANDLE) return;
      VkDevice dev = owner->device;
      if (!owner->device_lost) vkDeviceWaitIdle(dev);
      for (int i = 0; i < GP_COUNT; ++i)
        if (pipes[i]) vkDestroyPipeline(dev, pipes[i], nullptr);
      if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
      if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
      if (pool) vkDestroyDescriptorPool(dev, pool, nullptr);
      auto del = [&](VkBuffer b, VkDeviceMemory m) {
        if (b) vkDestroyBuffer(dev, b, nullptr);
        if (m) vkFreeMemory(dev, m, nullptr);
      };
      del(s_buf, s_mem); del(kv_buf, kv_mem); del(st_buf, st_mem);
    }

    void reset() {
      if (!im) return;
      if (im->device_lost) return;   // memory contents are undefined after device loss
      if (im->device != VK_NULL_HANDLE) vkDeviceWaitIdle(im->device);
      if (st_map) std::memset(st_map, 0, static_cast<size_t>(st_size));
      if (kv_map) std::memset(kv_map, 0, static_cast<size_t>(kv_size));
    }

    bool save_state(std::string& err) {
      if (!im || im->device_lost) {
        err = "Vulkan device unusable; cannot save prompt state";
        return false;
      }
      if (!st_map || !kv_map) { err = "graph not initialized"; return false; }
      saved_st.resize(static_cast<size_t>(st_size) / sizeof(float));
      std::memcpy(saved_st.data(), st_map, static_cast<size_t>(st_size));
      size_t need = 0;
      for (uint32_t s = 0; s < 48; ++s)
        if (plocal[s]) need += static_cast<size_t>(pcap[s]) * 4096ull;
      saved_local_kv.resize(need);
      size_t off = 0;
      for (uint32_t s = 0; s < 48; ++s) {
        if (!plocal[s]) continue;
        const size_t bytes = static_cast<size_t>(pcap[s]) * 4096ull;
        const size_t src = static_cast<size_t>(pkv_half[s]) * 2ull;
        if (src + bytes > kv_size) { err = "graph KV layout mismatch"; return false; }
        std::memcpy(saved_local_kv.data() + off, kv_map + src, bytes);
        off += bytes;
      }
      return true;
    }

    bool restore_state(std::string& err) {
      if (!im || im->device_lost) {
        err = "Vulkan device unusable; cannot restore prompt state";
        return false;
      }
      if (!st_map || !kv_map) { err = "graph not initialized"; return false; }
      if (saved_st.size() * sizeof(float) != st_size) {
        err = "no saved graph prompt state";
        return false;
      }
      size_t need = 0;
      for (uint32_t s = 0; s < 48; ++s)
        if (plocal[s]) need += static_cast<size_t>(pcap[s]) * 4096ull;
      if (saved_local_kv.size() != need) {
        err = "no saved graph local KV state";
        return false;
      }
      std::memcpy(st_map, saved_st.data(), static_cast<size_t>(st_size));
      size_t off = 0;
      for (uint32_t s = 0; s < 48; ++s) {
        if (!plocal[s]) continue;
        const size_t bytes = static_cast<size_t>(pcap[s]) * 4096ull;
        const size_t dst = static_cast<size_t>(pkv_half[s]) * 2ull;
        if (dst + bytes > kv_size) { err = "graph KV layout mismatch"; return false; }
        std::memcpy(kv_map + dst, saved_local_kv.data() + off, bytes);
        off += bytes;
      }
      return true;
    }

    void run_layer(uint32_t phys, uint32_t slot, bool has_mg, uint32_t msg_idx,
                   uint32_t pos, uint32_t& nb, const ModelConfig& cfg) {
      const LayerOff& q = lo[phys];
      const bool local = plocal[slot];
      const float eps = cfg.rms_norm_eps;
      const uint32_t dim = 2304;
      const uint32_t dimb = dim * 4u;
      const bool is_loop = (phys >= cfg.core_start && phys < cfg.core_end);
      const bool boundary = (phys % 6u) == 0u;

      // 1. Fused attention input: block-attn residual (+ message gate) + RMSNorm + R51.
      if (!(bench_skip & 1)) {
        GPC_BlockMgRot p{};
        p.bs_off = o_bs; p.partial_off = o_partial; p.query_off = q.attn_in_query;
        p.base_row = 0;
        p.n_rows = (phys == 0) ? 0u : nb;
        p.is_phys0 = (phys == 0) ? 1u : 0u;
        p.has_mg = (has_mg && !(bench_f & 32768)) ? 1u : 0u;
        p.msg_base_off = o_msgs + (msg_idx * 4u) * dimb;
        p.mg_down0 = q.mg_down[0]; p.mg_down1 = q.mg_down[1]; p.mg_down2 = q.mg_down[2];
        p.mg_forget0 = q.mg_forget[0]; p.mg_forget1 = q.mg_forget[1]; p.mg_forget2 = q.mg_forget[2];
        p.mg_msg0 = q.mg_msg[0]; p.mg_msg1 = q.mg_msg[1]; p.mg_msg2 = q.mg_msg[2];
        if (local) { p.ln_w0 = q.input_ln; p.ln_w1 = q.input_ln; p.ln_w2 = q.input_ln; }
        else { p.ln_w0 = q.q_input_ln; p.ln_w1 = q.k_input_ln; p.ln_w2 = q.v_input_ln; }
        p.sg_off = q.sg_attn_in; p.q_off = q.Q_attn_in;
        p.xnorm_off = o_xnorm; p.xrot_off = o_xrot;
        bool par = !has_mg;
        p.flags = (local ? 1u : 0u) | (par ? 16u : 0u);
        if (bench_f & 512) p.flags &= ~16u;
        p.eps = eps;
        uint32_t grid = (local && !has_mg) ? 1u : 3u;
        if (phys == 0) grid = 1u;
        bool py = par && !(bench_f & 512);
        disp(GP_BLOCKMGROT, 0, &p, sizeof(p), grid, py ? 9u : 1u);
      }
      const bool shared_q = local && !has_mg;

      // 2. EoRA q projection + attention projections (independent, single barrier).
      hold_barrier = true;
      if ((bench_skip & 2) == 0 && is_loop) {
        GPC_LoraB plb{q.q_eora_B, o_xnorm, o_uq, 32u, 2304u, 0u};
        disp(GP_LORA, 0, &plb, sizeof(plb), 32);
      }
      const uint32_t x0 = o_xrot;
      const uint32_t x1 = shared_q ? o_xrot : o_xrot + dimb;
      const uint32_t x2 = shared_q ? o_xrot : o_xrot + 2u * dimb;
      if (!(bench_skip & 2)) {
      matvec(GP_MAT4, q.sp_q, q.q_sc, x0, o_qraw, 3072u, dim);
      matvec(GP_MAT4, q.sp_og, q.og_sc, x0, o_ograw, 3072u, dim);
      matvec(GP_MAT4, q.sp_rel, q.rel_sc, x0, o_relraw, 384u, dim);
      const uint32_t kpipe = w_kv_nf5(phys) ? GP_MAT5 : GP_MAT4;
      matvec(kpipe, q.sp_k, q.k_sc, x1, o_kraw, 1024u, dim);
      matvec(kpipe, q.sp_v, q.v_sc, x2, o_vraw, 1024u, dim);
      }
      hold_barrier = false;
      barrier();

      // 3. Fused attention prep (Q/rel/sink + EoRA q add + rel_bias + KV sconv/store).
      if (!(bench_skip & 4)) {
        GPC_AttnPrep pp{};
        pp.q_raw_off = o_qraw; pp.rel_raw_off = o_relraw; pp.qscale_off = q.q_norm_scale;
        pp.rscale_off = q.rel_norm_scale; pp.sinkw_off = q.sink_proj; pp.xnorm_off = o_xnorm;
        pp.q_ready_off = o_qready; pp.rel_ready_off = o_relready; pp.rel_bias_off = o_relbias;
        pp.rel_proj_off = q.rel_proj; pp.sink_off = o_sink; pp.pos = pos;
        pp.flags = local ? 0u : (compress_kv ? 3u : 1u);
        pp.eora_a_off = q.q_eora_A; pp.eora_u_off = o_uq; pp.has_eora = is_loop ? 1u : 0u;
        pp.k_raw_off = o_kraw; pp.v_raw_off = o_vraw;
        pp.xnorm1_off = local ? 0u : (o_xnorm + dimb);
        pp.xnorm2_off = local ? 0u : (o_xnorm + 2u * dimb);
        pp.k_w_off = q.k_sconv_w; pp.v_w_off = q.v_sconv_w;
        pp.k_sw_off = q.k_sconv_sw; pp.k_wp_off = q.k_sconv_wp;
        pp.v_sw_off = q.v_sconv_sw; pp.v_wp_off = q.v_sconv_wp;
        pp.k_state_idx = pstate[slot] + 0u; pp.v_state_idx = pstate[slot] + 3072u;
        pp.cache_base_half = pkv_half[slot]; pp.cache_cap = pcap[slot];
        disp(GP_ATTNPREP, 0, &pp, sizeof(pp), 32);
      }

      // 4. Attention chunk + merge.
      const uint32_t tokens = local ? std::min(pos + 1u, 1024u) : (pos + 1u);
      const uint32_t nchunks = (tokens + 127u) / 128u;
      if (!(bench_skip & 8)) {
        GPC_AttnChunk pa{o_qready, o_relbias, o_parto, o_partm, o_partl,
                         pkv_half[slot], pcap[slot], pos, max_chunks, local ? 1u : 0u,
                         (!local && compress_kv) ? 1u : 0u};
        disp(GP_ATTNCHUNK, 0, &pa, sizeof(pa), 24, nchunks);
      }
      if (!(bench_skip & 8)) {
        GPC_AttnMerge pm{o_parto, o_partm, o_partl, o_sink, o_ograw, q.sg_o_in,
                         o_ounrot, o_omid, max_chunks, nchunks,
                         (!local && compress_kv) ? 1u : 0u};
        disp(GP_ATTNMERGE, 0, &pm, sizeof(pm), 24);
      }
      // 5. EoRA o projection (loraB) + o_h8q3 (independent, single barrier).
      hold_barrier = true;
      if ((bench_skip & 16) == 0 && is_loop) {
        GPC_LoraB plo{q.o_eora_B, o_ounrot, o_uo, 32u, 3072u, 1u};
        disp(GP_LORA, 0, &plo, sizeof(plo), 32);
      }
      if (!(bench_skip & 16)) {
        GPC_OH8Q3 po{o_omid, q.Q_o_in, o_orot};
        disp(GP_OH8Q3, 0, &po, sizeof(po), 1);
      }
      hold_barrier = false;
      barrier();

      // 6. Fused o projection + EoRA + post-attention sconv + residual/boundary.
      if (!(bench_skip & 32)) {
        GPC_OprojFused po{q.sp_o.off, q.o_sc, o_orot, q.o_eora_A, o_uo, q.post_attn_sconv_w,
                          pstate[slot] + 6144u, o_partial, o_bs,
                          boundary ? (phys / 6u) : 0xffffffffu, is_loop ? 1u : 0u, dim, 3072u};
        disp_chunk(GP_OPROJFUSED, q.sp_o, &po, sizeof(po), 36);
        if (boundary) nb += 1u;
      }

      // 7. Fused MLP residual (+ message gate) + RMSNorm + R51 + router/top-8.
      if (!(bench_skip & 64)) {
        GPC_BlockMgRot p{};
        p.bs_off = o_bs; p.partial_off = o_partial; p.query_off = q.mlp_in_query;
        p.base_row = 0; p.n_rows = nb; p.is_phys0 = 0; p.has_mg = (has_mg && !(bench_f & 32768)) ? 1u : 0u;
        p.msg_base_off = o_msgs + (msg_idx * 4u + 3u) * dimb;
        p.mg_down0 = q.mg_down[3]; p.mg_down1 = q.mg_down[3]; p.mg_down2 = q.mg_down[3];
        p.mg_forget0 = q.mg_forget[3]; p.mg_forget1 = q.mg_forget[3]; p.mg_forget2 = q.mg_forget[3];
        p.mg_msg0 = q.mg_msg[3]; p.mg_msg1 = q.mg_msg[3]; p.mg_msg2 = q.mg_msg[3];
        p.ln_w0 = q.post_attn_ln; p.ln_w1 = q.post_attn_ln; p.ln_w2 = q.post_attn_ln;
        p.sg_off = q.sg_gu; p.q_off = q.Q_gu;
        p.xnorm_off = o_mlpxnorm; p.xrot_off = o_mlpxrot;
        bool par = !has_mg;
        // No message gate: parallel R51 across grid.y=9 and distribute router
        // scoring across the same 9 workgroups, then run the top-8 dispatch.
        // With a message gate: single workgroup, fused router + top-8.
        p.flags = par ? (16u | 32u) : 8u;
        p.router_w_off = q.router_w; p.router_bias_off = q.router_bias;
        p.router_scores_off = o_router_scores; p.top_idx_off = o_topidx; p.top_w_off = o_topw;
        p.eps = eps;
        disp(GP_BLOCKMGROT, 0, &p, sizeof(p), 1, par ? 9u : 1u);
        if (par) {
          GPC_Top8 pt{o_router_scores, o_topidx, o_topw};
          disp(GP_TOP8, 0, &pt, sizeof(pt), 1);
        }
        if (bench_f & 1024) {
          GPC_Router pr{q.router_w, o_mlpxnorm, o_router_scores, q.router_bias, phys};
          disp(GP_ROUTER, 0, &pr, sizeof(pr), 128);
          GPC_Top8 pt{o_router_scores, o_topidx, o_topw};
          disp(GP_TOP8, 0, &pt, sizeof(pt), 1);
        }
      }

      // 8. MoE: GU -> SwiGLU+R51 -> DN -> reduce + sconv + residual.
      if (!(bench_skip & 128)) {
        if (!(bench_f & 8192)) {
          GPC_HybMulti pg{q.sp_gu.off, o_mlpxrot, o_gu, 2304u, 2304u, q.moe_meta, o_topidx,
                          0u, 0u, q.moe_gu_al, 8u, 0u};
          disp_chunk(GP_HYB, q.sp_gu, &pg, sizeof(pg), 8u * 18u * 4u);
        }
        if (!(bench_f & 2048)) {
          GPC_Swiglu psw{o_gu, q.sg_dn, q.Q_dn, o_dnrot};
          disp(GP_SWIGLU, 0, &psw, sizeof(psw), 9, 8);
        }
        if (!(bench_f & 16384)) {
          GPC_HybMulti pd{q.sp_dn.off, o_dnrot, o_dnout, 2304u, 1152u, q.moe_meta, o_topidx,
                          1152u * 4u, 1u, q.moe_dn_al, 8u, 0u};
          disp_chunk(GP_HYB, q.sp_dn, &pd, sizeof(pd), 8u * 18u * 2u);
        }
        if (!(bench_f & 4096)) {
          GPC_Reduce prd{o_dnout, o_topw, q.post_mlp_sconv_w, pstate[slot] + 13056u, o_partial, dim};
          disp(GP_REDUCE, 0, &prd, sizeof(prd), 9);
        }
      }
    }

    // Small helper so run_layer compiles before w is in scope.
    bool w_kv_nf5(uint32_t phys) const { return kv_nf5_mask & (1u << phys); }
    uint32_t kv_nf5_mask = 0;

    bool step(const FV51Weights& w, uint32_t token_id, uint32_t pos, float* logits_out, std::string& err) {
      if (im->device_lost) {
        err = "Vulkan device unusable after an earlier device error; recreate the engine or reboot";
        return false;
      }
      if (pos >= max_seq) {
        err = "position exceeds max_seq (" + std::to_string(pos) + " >= " + std::to_string(max_seq) + ")";
        return false;
      }
      // CPU embedding lookup + embed norm.
      static thread_local std::vector<float> emb;
      emb.resize(2304);
      decode_embed_and_norm(w, token_id, emb.data());
      std::memcpy(s_map + o_partial, emb.data(), 2304u * 4u);

      if (vkResetCommandBuffer(im->cmd, 0) != VK_SUCCESS) { err = "vkResetCommandBuffer failed"; return false; }
      VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      if (vkBeginCommandBuffer(im->cmd, &bi) != VK_SUCCESS) { err = "vkBeginCommandBuffer failed"; return false; }

      const ModelConfig& cfg = w.cfg();
      const float eps = cfg.rms_norm_eps;
      uint32_t nb = 0;

      for (uint32_t phys = 0; phys < 6; ++phys) run_layer(phys, phys, false, 0, pos, nb, cfg);
      copy_scratch(o_partial, o_preloop, 2304u * 4u);
      for (uint32_t phys = 6; phys < 18; ++phys) run_layer(phys, phys, false, 0, pos, nb, cfg);
      for (uint32_t iter = 1; iter <= 2; ++iter) {
        GPC_BlockRes pc{o_bs, o_partial, o_msg_query, o_msgs, 2u, 1u, 48u, 2304u, eps};
        disp(GP_BLOCKRES, 0, &pc, sizeof(pc), 48);
        copy_scratch(o_preloop, o_partial, 2304u * 4u);
        nb = 1;
        uint32_t slot_base = (iter == 1) ? 24u : 36u;
        for (uint32_t phys = 6; phys < 18; ++phys) {
          run_layer(phys, slot_base + (phys - 6), true, phys - 6, pos, nb, cfg);
        }
      }
      for (uint32_t phys = 18; phys < 24; ++phys) run_layer(phys, phys, false, 0, pos, nb, cfg);

      // Head: only needed when the caller asks for logits. Prompt tokens that
      // throw the logits away skip the entire LM head (~7% of weights/token).
      if (logits_out) {
        GPC_BlockMgRot hm{};
        hm.bs_off = o_bs; hm.partial_off = o_partial; hm.query_off = o_head_final_query;
        hm.base_row = 0; hm.n_rows = nb; hm.is_phys0 = 0; hm.has_mg = 0;
        hm.ln_w0 = o_head_final_norm; hm.ln_w1 = o_head_final_norm; hm.ln_w2 = o_head_final_norm;
        hm.sg_off = o_head_sg; hm.q_off = o_head_Q;
        hm.xnorm_off = o_mlpxnorm; hm.xrot_off = o_mlpxrot;
        hm.flags = 16u; hm.eps = eps;
        disp(GP_BLOCKMGROT, 0, &hm, sizeof(hm), 1, 9u);
        hold_barrier = true;
        matvec(GP_MAT4, sp_head_t1, o_head_t1_sc, o_mlpxrot, o_headraw, 32768u, 2304u);
        matvec(GP_MAT3, sp_head_t2, o_head_t2_sc, o_mlpxrot, o_headraw + 32768u * 4u, 65536u, 2304u);
        {
          GPC_Matvec pt{sp_head_t3.off, o_head_t3_al, o_mlpxrot, o_headraw + 98304u * 4u, 101696u, 2304u};
          disp_chunk(GP_HEAD3, sp_head_t3, &pt, sizeof(pt), 795u * 4u);
        }
        {
          GPC_HeadT0 p0{o_head_t0w, o_mlpxnorm, o_headraw + (98304u + 4u * 101696u) * 4u, 58u};
          disp(GP_HEAD0, 0, &p0, sizeof(p0), 1);
        }
        hold_barrier = false;
        barrier();
      }

      host_barrier(im->cmd);
      if (vkEndCommandBuffer(im->cmd) != VK_SUCCESS) { err = "vkEndCommandBuffer failed"; return false; }
      VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      si.commandBufferCount = 1;
      si.pCommandBuffers = &im->cmd;
      if (vkResetFences(im->device, 1, &im->fence) != VK_SUCCESS) {
        im->device_lost = true;
        err = "vkResetFences failed";
        return false;
      }
      const auto t0 = std::chrono::steady_clock::now();
      const VkResult sr = vkQueueSubmit(im->queue, 1, &si, im->fence);
      if (sr != VK_SUCCESS) {
        im->device_lost = true;
        err = (sr == VK_ERROR_DEVICE_LOST) ? "Vulkan device lost (Aurora GPU fault); reboot required"
                                           : "vkQueueSubmit failed";
        return false;
      }
      // Short spin for low latency, then a blocking wait with a bounded timeout.
      if (!im->wait_for_fence(im->fence, true, err)) return false;
      const auto t1 = std::chrono::steady_clock::now();
      last_ms = std::chrono::duration<double>(t1 - t0).count() * 1e3;
      im->wait_ms += last_ms;
      im->batches += 1;


      if (logits_out) {
        const float* raw = reinterpret_cast<const float*>(s_map + o_headraw);
        const uint32_t* fwd = w.head_fwd_perm();
        const float cap = cfg.final_logit_softcap;
        auto work = [&](uint32_t part) {
          const uint32_t p0 = (98304u * part) / 4u;
          const uint32_t p1 = (98304u * (part + 1u)) / 4u;
          for (uint32_t p = p0; p < p1; ++p) logits_out[fwd[p]] = cap * std::tanh(raw[p] / cap);
          const float* t3 = raw + 98304u;
          const uint32_t q0 = (101696u * part) / 4u;
          const uint32_t q1 = (101696u * (part + 1u)) / 4u;
          for (uint32_t p = q0; p < q1; ++p) {
            const float v = t3[p] + t3[101696u + p] + t3[2u * 101696u + p] + t3[3u * 101696u + p];
            logits_out[fwd[98304u + p]] = cap * std::tanh(v / cap);
          }
        };
        std::thread th[3];
        for (int i = 0; i < 3; ++i) th[i] = std::thread(work, uint32_t(i + 1));
        work(0);
        for (int i = 0; i < 3; ++i) th[i].join();
        const float* t0p = raw + 98304u + 4u * 101696u;
        for (uint32_t r = 0; r < 58u; ++r) {
          logits_out[fwd[200000u + r]] = cap * std::tanh(t0p[r] / cap);
        }
      }

      return true;
    }
  };

  Graph* graph = nullptr;

  bool graph_init(const FV51Weights& w, uint32_t max_seq, std::string& err) {
    if (graph) {
      if (graph->max_seq != max_seq) {
        err = "graph already initialized with a different max_seq";
        return false;
      }
      return true;
    }
    graph = new Graph();
    if (!graph->init(this, w, max_seq, err)) {
      graph->destroy(this);
      delete graph;
      graph = nullptr;
      return false;
    }
    for (uint32_t L = 0; L < 24; ++L) if (w.layer(L).kv_is_nf5) graph->kv_nf5_mask |= (1u << L);
    return true;
  }

  bool graph_step(const FV51Weights& w, uint32_t token_id, uint32_t pos, float* logits_out, std::string& err) {
    if (!graph) { err = "graph not initialized"; return false; }
    return graph->step(w, token_id, pos, logits_out, err);
  }

  void graph_reset() { if (graph) graph->reset(); }

  bool graph_save_state(std::string& err) {
    if (!graph) { err = "graph not initialized"; return false; }
    return graph->save_state(err);
  }

  bool graph_restore_state(std::string& err) {
    if (!graph) { err = "graph not initialized"; return false; }
    return graph->restore_state(err);
  }

  void graph_destroy() {
    if (graph) {
      graph->destroy(this);
      delete graph;
      graph = nullptr;
    }
  }

  void destroy() {
    graph_destroy();
    if (device != VK_NULL_HANDLE) {
      if (!device_lost) vkDeviceWaitIdle(device);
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
      del(lut32_buf, lut32_mem); del(lut128k_buf, lut128k_mem); del(cb32_buf, cb32_mem); del(hlut_buf, hlut_mem);
      for (auto& p : pipelines) if (p) vkDestroyPipeline(device, p, nullptr);
      if (pl) vkDestroyPipelineLayout(device, pl, nullptr);
      if (dsl) vkDestroyDescriptorSetLayout(device, dsl, nullptr);
      if (desc_pool) vkDestroyDescriptorPool(device, desc_pool, nullptr);
      if (pipe_cache) vkDestroyPipelineCache(device, pipe_cache, nullptr);
      if (fence) vkDestroyFence(device, fence, nullptr);
      if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
    instance = VK_NULL_HANDLE;
    device = VK_NULL_HANDLE;
    x_buf = out_buf = dummy_buf = lut32_buf = lut128k_buf = cb32_buf = hlut_buf = VK_NULL_HANDLE;
    x_mem = out_mem = dummy_mem = lut32_mem = lut128k_mem = cb32_mem = hlut_mem = VK_NULL_HANDLE;
    x_map = out_map = lut32_map = lut128k_map = nullptr;
    pl = VK_NULL_HANDLE;
    dsl = VK_NULL_HANDLE;
    desc_pool = VK_NULL_HANDLE;
    fence = VK_NULL_HANDLE;
    pipe_cache = VK_NULL_HANDLE;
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
  graph_ok_ = false;
  graph_info_.clear();
}

const VulkanBackend::GpuSpan* VulkanBackend::span_of(const void* host_ptr, std::string& err) const {
  auto it = spans_.find(host_ptr);
  if (it == spans_.end()) {
    err = "tensor pointer not uploaded to Vulkan";
    return nullptr;
  }
  return &it->second;
}

bool VulkanBackend::init(const FV51Weights& w, std::string& err, bool allow_software) {
  shutdown();
  impl_ = new Impl();
  uint64_t wb = 0;
  if (!impl_->init(w, err, wb, allow_software)) {
    shutdown();
    return false;
  }
  spans_ = impl_->spans;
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
    VkDescriptorSet set = im.make_set(sp->chunk, im.cb32_buf, sa->chunk, err);
    if (!set) return false;
    const uint32_t blocks = (2304u + 767u) / 768u;
    const uint32_t ns = 2304u / 576u;
    for (uint32_t k = 0; k < 8; ++k) {
      PHyb pc{};
      pc.pay_off = sp->off; pc.x_off = 0; pc.out_off = k * ns * 2304u * 4u;
      pc.out_dim = 2304; pc.in_dim = 2304; pc.ex_count = 1; pc.x_stride = 0; pc.reserved = 0;
      pc.er[0] = r_gu[k]; pc.eoff[0] = off_gu[k];
      pc.eal[0] = static_cast<uint32_t>(sa->off + uint64_t(experts[k]) * 2304u * 2u);
      const uint64_t pay_end = uint64_t(sp->off) + off_gu[k];
      if (pay_end > 0xffffffffULL) { err = "weight offset overflow"; return false; }
      im.record_hyb32(int(r_gu[k]), set, pc, blocks * ns);
    }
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
    VkDescriptorSet set = im.make_set(sp->chunk, im.cb32_buf, sa->chunk, err);
    if (!set) return false;
    const uint32_t blocks = (2304u + 767u) / 768u;
    const uint32_t ns = 1152u / 576u;
    for (uint32_t k = 0; k < 8; ++k) {
      PHyb pc{};
      pc.pay_off = sp->off; pc.x_off = k * 1152u * 4u; pc.out_off = k * ns * 2304u * 4u;
      pc.out_dim = 2304; pc.in_dim = 1152; pc.ex_count = 1; pc.x_stride = 0; pc.reserved = 0;
      pc.er[0] = r_dn[k]; pc.eoff[0] = off_dn[k];
      pc.eal[0] = static_cast<uint32_t>(sa->off + uint64_t(experts[k]) * 2304u * 2u);
      const uint64_t pay_end = uint64_t(sp->off) + off_dn[k];
      if (pay_end > 0xffffffffULL) { err = "weight offset overflow"; return false; }
      im.record_hyb32(int(r_dn[k]), set, pc, blocks * ns);
    }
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


bool VulkanBackend::graph_init(const FV51Weights& w, uint32_t max_seq, std::string& err) {
  if (!ok_ || !impl_) { err = "vulkan backend not initialized"; return false; }
  bool r = impl_->graph_init(w, max_seq, err);
  if (r) {
    graph_ok_ = true;
    graph_info_ = impl_->graph ? impl_->graph->info : std::string();
  } else {
    graph_ok_ = false;
    graph_info_.clear();
  }
  return r;
}

bool VulkanBackend::graph_step(const FV51Weights& w, uint32_t token_id, uint32_t pos,
                               float* logits_out, std::string& err) {
  if (!ok_ || !impl_) { err = "vulkan backend not initialized"; return false; }
  bool r = impl_->graph_step(w, token_id, pos, logits_out, err);
  wait_ms_total_ = impl_->wait_ms;
  batch_count_ = impl_->batches;
  return r;
}

void VulkanBackend::graph_reset() {
  if (impl_) impl_->graph_reset();
}

bool VulkanBackend::graph_save_state(std::string& err) {
  if (!ok_ || !impl_) { err = "vulkan backend not initialized"; return false; }
  return impl_->graph_save_state(err);
}

bool VulkanBackend::graph_restore_state(std::string& err) {
  if (!ok_ || !impl_) { err = "vulkan backend not initialized"; return false; }
  return impl_->graph_restore_state(err);
}

uint64_t VulkanBackend::graph_kv_bytes() const {
  return (impl_ && impl_->graph) ? impl_->graph->kv_size : 0;
}

double VulkanBackend::graph_last_step_ms() const {
  return (impl_ && impl_->graph) ? impl_->graph->last_ms : 0.0;
}

std::string VulkanBackend::graph_info() const { return graph_info_; }

}  // namespace n2
