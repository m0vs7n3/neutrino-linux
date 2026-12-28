uint load16(uint byte_off) {
  uint w = pay[byte_off >> 2];
  return (w >> ((byte_off & 3u) * 8u)) & 0xffffu;
}
