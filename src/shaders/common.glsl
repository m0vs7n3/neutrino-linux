float ldf(uint off) { return uintBitsToFloat(s[off >> 2]); }
float ldsh(uint off) { uint w = s[off >> 2]; return unpackHalf2x16((off & 2u) != 0u ? (w >> 16) : w).x; }
void stf(uint off, float v) { s[off >> 2] = floatBitsToUint(v); }
float r16(float x) { return unpackHalf2x16(packHalf2x16(vec2(x, 0.0))).x; }
