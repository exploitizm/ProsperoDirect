#!/usr/bin/env python3
"""Make build/compute/compute.bin: compute shaders over the operations games use, compiled for the console, with reference answers.

  python3 tests/compute/gen.py [--out DIR] [--list]

Needs glslangValidator, build/shaderc/pdirect-cc (tools/shaderc/build.py) and build/compute/vk_compute (tools/ref/vk_compute.c),
which runs the same SPIR-V on a Vulkan driver, Mesa's Lavapipe. All shaders here are our own. The console step `compute`
(probes/compute.c) runs the file; tests/compute/content.h describes it and the inputs.
"""
import argparse
import re
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEAD = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#extension GL_KHR_shader_subgroup_vote : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_KHR_shader_subgroup_shuffle : enable
#extension GL_KHR_shader_subgroup_quad : enable
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_EXT_spirv_intrinsics : require
#extension GL_EXT_texture_shadow_lod : enable
layout(local_size_x = %d) in;
layout(std140, binding = 0) uniform Constants { uvec4 u[256]; };
layout(std430, binding = 1) readonly restrict buffer In { uint i[]; };
layout(std430, binding = 2) buffer Out { uint o[]; };
layout(binding = 4) uniform sampler2D t2;
layout(binding = 5) uniform sampler2DArray ta;
layout(binding = 6) uniform sampler3D t3;
layout(binding = 7) uniform samplerCube tc;
layout(binding = 8) uniform samplerCubeArray tca;
layout(binding = 9) uniform sampler2DShadow ts;
layout(binding = 10) uniform sampler2DArrayShadow tsa;
layout(binding = 11) uniform usampler2D tu;
layout(binding = 12, r32ui) uniform coherent uimage2D iu;
layout(binding = 13, rgba8) uniform coherent image2D ic;
layout(binding = 14, r32ui) uniform coherent uimage3D i3;
spirv_instruction(set = "GLSL.std.450", id = 79) float nmin(float a, float b);
spirv_instruction(set = "GLSL.std.450", id = 80) float nmax(float a, float b);
spirv_instruction(set = "GLSL.std.450", id = 81) float nclamp(float x, float a, float b);
uint fb(float x) { return floatBitsToUint(x); }
uint b(bool x) { return x ? 1u : 0u; }
uint lo(uint64_t x) { return uint(x); }
uint hi(uint64_t x) { return uint(x >> 32); }
// Inputs number n, operand k (content.h): F floats, R random bits, S small integers, P special floats, U floats in 0 to 1
#define F(k) uintBitsToFloat(i[(n * 5u + k * 131u) & 1023u])
#define R(k) i[1024u + ((n * 5u + k * 131u) & 1023u)]
#define S(k) int(i[2048u + ((n * 5u + k * 131u) & 1023u)])
#define P(k) uintBitsToFloat(i[3072u + ((n * 7u + k * 37u) & 511u)])
#define U(k) uintBitsToFloat(i[3584u + ((n * 5u + k * 131u) & 511u)])
#define L(k) (uint64_t(R(k)) << 32 | uint64_t(R(k + 3)))
"""
THREADS = 256                    # 4 groups of 64
TESTS = []


def add(name, glsl, words, tol=None, groups=(4, 1, 1), ref=None, wave=0, size=64):
    TESTS.append(dict(name=name, glsl=HEAD % size + glsl, words=words, tol=tol, groups=groups, ref=HEAD % size + ref if ref else None, wave=wave))


def op(name, *exprs, tol=None, pre="", uniform=True):
    """Expressions of type uint over F, R, S...: once with a different input in each thread, once with the group's common input."""
    k = len(exprs)
    put = " ".join(f"o[at + {j}u] = r{j};" for j in range(k))
    calc = " ".join(f"uint r{j} = {e};" for j, e in enumerate(exprs))
    add(name, f"void main() {{ uint t = gl_WorkGroupID.x * 64u + gl_LocalInvocationIndex, n = t, at = t * {k}u; {pre} {calc} {put} }}\n", THREADS * k, tol)
    if uniform:
        add(name + " uniform", f"""void main() {{ uint t = gl_WorkGroupID.x * 64u + gl_LocalInvocationIndex, at = t * {k}u;
    for (uint j = 0u; j < 16u; j++) {{ uint n = gl_WorkGroupID.x * 16u + j; {pre} {calc} if ((t & 15u) == j) {{ {put} }} }} }}\n""", THREADS * k, tol)


def scalar_ops():
    e = 2e-6
    op("fadd fsub", "fb(F(0u) + F(1u))", "fb(F(0u) - F(1u))", tol=e)
    op("fmul fneg fabs", "fb(F(0u) * F(1u))", "fb(-F(0u) * abs(F(1u)))", "fb(-abs(F(2u)) + F(0u))", tol=e)
    op("fma", "fb(fma(F(0u), F(1u), F(2u)))", "fb(fma(-F(0u), F(1u), F(2u)))", "fb(fma(F(0u), F(1u), -abs(F(2u))))", tol=e)
    op("precise mul add", "fb(a)", "fb(c)", pre="precise float a = F(0u) * F(1u) + F(2u); precise float c = F(0u) * F(1u) - F(2u) * F(3u);", tol=e)
    op("fma with constants", "fb(fma(F(0u), 3.25, F(1u)))", "fb(fma(F(0u), F(1u), 0.3712))", "fb(fma(F(0u), 2.0, 1.0))", tol=e)
    op("fdiv", "fb(F(0u) / F(1u))", tol=4e-6)
    op("rcp", "fb(1.0 / F(0u))", tol=4e-6)
    op("sqrt", "fb(sqrt(abs(F(0u))))", tol=4e-6)
    op("inversesqrt", "fb(inversesqrt(abs(F(0u))))", tol=4e-6)
    op("ceil floor", "fb(ceil(F(0u)))", "fb(floor(F(0u)))")
    op("trunc roundEven", "fb(trunc(F(0u)))", "fb(roundEven(F(0u)))", "fb(roundEven(float(S(0u)) * 0.5))")
    op("fract", "fb(fract(F(0u)))", tol=e)
    op("fmin fmax", "fb(min(F(0u), F(1u)))", "fb(max(F(0u), F(1u)))", "fb(min(max(F(0u), F(1u)), F(2u)))", "fb(max(min(F(0u), F(1u)), F(2u)))")
    op("nmin nmax", "fb(nmin(P(0u), P(1u)))", "fb(nmax(P(0u), P(1u)))", tol=0)
    op("nclamp", "fb(nclamp(P(0u), 0.0, 1.0))", "fb(nclamp(P(0u), -2.0, 2.0))", tol=0)
    op("clamp", "fb(clamp(F(0u), 0.0, 1.0))", "fb(clamp(F(0u), -1.5, abs(F(1u))))")
    op("saturated sum", "fb(clamp(F(0u) + F(1u), 0.0, 1.0))", "fb(clamp(F(0u) * F(1u), 0.0, 1.0))", "fb(clamp(fma(F(0u), F(1u), F(2u)), 0.0, 1.0))", tol=e)
    op("output factors", "fb((F(0u) + F(1u)) * 2.0)", "fb((F(0u) - F(1u)) * 4.0)", "fb((F(0u) * F(1u)) * 0.5)", tol=e)
    op("mix", "fb(mix(F(0u), F(1u), U(0u)))", tol=e)
    op("exp2", "fb(exp2(F(0u) * 0.125))", tol=1e-5)
    op("log2", "fb(log2(abs(F(0u))))", tol=1e-5)
    op("pow", "fb(pow(abs(F(0u)), U(0u) * 3.0))", tol=5e-5)
    op("sin", "fb(sin(F(0u)))", tol=1e-4)
    op("cos", "fb(cos(F(0u)))", tol=1e-4)
    op("dot", "fb(dot(vec3(F(0u), F(1u), F(2u)), vec3(F(3u), F(4u), F(5u))))", "fb(dot(vec4(F(0u), F(1u), F(2u), F(6u)), vec4(U(3u), U(4u), U(5u), U(6u))))", tol=1e-5)
    op("normalize cross", "fb(v.x)", "fb(v.y)", "fb(v.z)", pre="vec3 v = cross(normalize(vec3(F(0u), F(1u), F(2u))), normalize(vec3(F(3u), F(4u), F(5u))));", tol=1e-5)
    op("fsign step", "fb(sign(F(0u)))", "fb(step(F(0u), F(1u)))", "fb(smoothstep(-8.0, 8.0, F(0u)))", tol=e)
    op("ldexp", "fb(ldexp(F(0u), S(0u) >> 4))", tol=0)
    for n, c in (("less", "<"), ("less equal", "<="), ("greater", ">"), ("greater equal", ">="), ("equal", "=="), ("not equal", "!=")):
        op(f"ordered {n}", f"b(P(0u) {c} P(1u))", f"b(F(0u) {c} F(1u))", f"b(P(0u) {c} 0.5)")
        op(f"negated {n}", f"b(!(P(0u) {c} P(1u)))", f"b(!(abs(P(0u)) {c} 1.5))")
    op("isnan isinf", "b(isnan(P(0u)))", "b(isinf(P(0u)))")
    op("float select", "fb(F(0u) < F(1u) ? F(2u) : F(3u))", "fb(F(0u) < 0.0 ? 0.0 : F(3u))", "b(F(0u) < F(1u) && F(2u) < F(3u) || F(4u) > 0.0)")
    op("logic", "b((R(0u) & 1u) == 0u ^^ (R(1u) & 1u) == 0u)", "b(!(S(0u) > 3 && S(1u) < 9))", "b(S(0u) > 3 || S(1u) < 9 && S(2u) == 1)")

    op("iadd isub", "R(0u) + R(1u)", "R(0u) - R(1u)", "R(0u) + 77u", "1000000u - R(0u)")
    op("imul", "R(0u) * R(1u)", "R(0u) * 17u", "uint(S(0u) * S(1u))")
    op("mulhi", "hi(uint64_t(R(0u)) * uint64_t(R(1u)))", "hi(uint64_t(int64_t(int(R(0u))) * int64_t(int(R(1u)))))")
    op("mul 32 to 64", "hi(x)", "lo(x)", pre="uint64_t x = uint64_t(R(0u)) * uint64_t(R(1u)) + uint64_t(R(2u));")
    op("divide by constants", "R(0u) / 7u", "R(0u) % 100u", "uint(int(R(0u)) / 9)", "uint(int(R(0u)) % 10)")
    op("udiv umod", "R(0u) / (R(1u) >> 12 | 1u)", "R(0u) % (R(1u) >> 12 | 1u)")
    op("idiv irem", "uint(int(R(0u)) / (S(1u) | 1))", "uint(abs(int(R(0u))) % (abs(S(1u)) | 1))")
    op("and or xor not", "R(0u) & R(1u)", "R(0u) | R(1u)", "R(0u) ^ R(1u)", "~R(0u)")
    op("andn orn", "R(0u) & ~R(1u)", "R(0u) | ~R(1u)", "~(R(0u) ^ R(1u))", "~(R(0u) & R(1u))")
    op("shifts", "R(0u) << (R(1u) & 31u)", "R(0u) >> (R(1u) & 31u)", "uint(int(R(0u)) >> (R(1u) & 31u))")
    op("shifts by constants", "R(0u) << 7", "R(0u) >> 13", "uint(int(R(0u)) >> 19)", "(R(0u) >> 8) & 255u")
    op("three operands", "(R(0u) << 3) + R(1u)", "R(0u) + R(1u) + R(2u)", "(R(0u) + R(1u)) << 5", "(R(0u) & R(1u)) | R(2u)", "(R(0u) << 9) | R(1u)", "R(0u) ^ R(1u) ^ R(2u)", "(R(0u) ^ R(1u)) + R(2u)")
    op("24-bit mad", "(R(0u) & 0xffffffu) * (R(1u) & 0xffu) + R(2u)", "uint((S(0u) * S(1u)) + S(2u))")
    op("umin umax", "min(R(0u), R(1u))", "max(R(0u), R(1u))", "clamp(R(0u), 1000u, 0x7fffffffu)")
    op("imin imax", "uint(min(S(0u), S(1u)))", "uint(max(S(0u), S(1u)))", "uint(clamp(S(0u), -5, 60))")
    op("iabs isign", "uint(abs(int(R(0u))))", "uint(sign(S(0u)))", "uint(-S(0u))")
    op("bitCount", "uint(bitCount(R(0u)))", "uint(bitCount(R(0u) & R(1u)))")
    op("bitfieldReverse", "bitfieldReverse(R(0u))")
    op("findLSB", "uint(findLSB(R(0u) & 0xffffff00u))", "uint(findLSB(R(0u) & 0u))")
    op("findMSB", "uint(findMSB(R(0u) >> (R(1u) & 31u)))", "uint(findMSB(int(R(0u)) >> (R(1u) & 31u)))", "uint(findMSB(0u & R(0u)))")
    op("bitfieldExtract", "bitfieldExtract(R(0u), int(R(1u) & 15u), int(R(2u) & 15u))", "uint(bitfieldExtract(int(R(0u)), int(R(1u) & 15u), int(R(2u) & 15u)))")
    op("bitfieldExtract constants", "bitfieldExtract(R(0u), 5, 11)", "uint(bitfieldExtract(int(R(0u)), 8, 8))", "uint(bitfieldExtract(int(R(0u)), 16, 16))")
    op("bitfieldInsert", "bitfieldInsert(R(0u), R(1u), int(R(2u) & 15u), int(R(3u) & 15u))", "bitfieldInsert(R(0u), R(1u), 4, 9)")
    op("carry borrow", "a", "c", "d", "e", pre="uint c, e; uint a = uaddCarry(R(0u), R(1u), c); uint d = usubBorrow(R(0u), R(1u), e);")
    for n, c in (("less", "<"), ("less equal", "<="), ("equal", "==")):
        op(f"integer {n}", f"b(R(0u) {c} R(1u))", f"b(int(R(0u)) {c} int(R(1u)))", f"b(S(0u) {c} S(1u))", f"b(S(0u) {c} 12)")
    op("integer select", "R(0u) < R(1u) ? R(2u) : R(3u)", "S(0u) == S(1u) ? 5u : R(3u)")

    op("add 64", "lo(x)", "hi(x)", "lo(y)", "hi(y)", pre="uint64_t x = L(0u) + L(1u), y = L(0u) - L(1u);")
    op("multiply 64", "lo(x)", "hi(x)", pre="uint64_t x = L(0u) * L(1u);")
    op("shift left 64", "lo(x)", "hi(x)", pre="uint64_t x = L(0u) << (R(2u) & 63u);")
    op("shift right 64", "lo(x)", "hi(x)", "lo(y)", "hi(y)", pre="uint64_t x = L(0u) >> (R(2u) & 63u), y = uint64_t(int64_t(L(0u)) >> (R(2u) & 63u));")
    op("funnel shift", "uint((uint64_t(R(0u)) << 32 | uint64_t(R(1u))) >> min(R(2u) & 63u, 32u))", "uint((uint64_t(R(0u)) << 32 | uint64_t(R(1u))) >> 11)")
    op("bits 64", "lo(L(0u) & L(1u) | L(2u))", "hi(L(0u) ^ L(1u))", "hi(~L(0u))")
    op("compare 64", "b(L(0u) < L(1u))", "b(int64_t(L(0u)) < int64_t(L(1u)))", "b(L(0u) == L(0u + (R(5u) & 1u)))")

    op("float to integer", "uint(int(F(0u)))", "uint(abs(F(0u)))", "uint(int(F(0u) * 1000.0))")
    op("integer to float", "fb(float(int(R(0u))))", "fb(float(R(0u)))", "fb(float(S(0u)))", "fb(float(R(0u) & 255u))", "fb(float((R(0u) >> 8) & 255u))", tol=1e-7)
    op("packHalf2x16", "packHalf2x16(vec2(F(0u), F(1u)))", "packHalf2x16(vec2(U(0u), 0.0))", tol="halves")
    op("unpackHalf2x16", "fb(v.x)", "fb(v.y)", pre="vec2 v = unpackHalf2x16(R(0u) & 0xbfffbfffu);", tol=1e-7)
    op("packUnorm", "packUnorm4x8(vec4(U(0u), U(1u), U(2u), F(0u)))")
    op("packUnorm2x16", "packUnorm2x16(vec2(U(0u), F(1u)))", tol="halves")
    op("packSnorm", "packSnorm4x8(vec4(U(0u), -U(1u), F(2u), F(0u)))")
    op("packSnorm2x16", "packSnorm2x16(vec2(-U(0u), F(1u)))", tol="halves")
    op("unpackUnorm", "fb(v.x)", "fb(v.w)", "fb(w.y)", pre="vec4 v = unpackUnorm4x8(R(0u)); vec2 w = unpackSnorm2x16(R(1u));", tol=1e-6)
    op("float16", "fb(float(x * y))", "fb(float(x + y))", "fb(float(fma(x, y, x)))", "fb(float(max(x, y)))",
       pre="float16_t x = float16_t(F(0u)), y = float16_t(U(1u));", tol=2e-3)
    op("mixed 16 and 32", "fb(float(float16_t(F(0u))) * F(1u) + F(2u))", "fb(fma(float(float16_t(U(0u))), F(1u), float(float16_t(U(2u)))))", tol=2e-3)
    op("int16", "uint(x * y)", "uint(x + y)", "uint(uint16_t(x) >> uint16_t(3))", "uint(int(max(x, y)))", "uint(int(x >> int16_t(2)))",
       pre="int16_t x = int16_t(R(0u)), y = int16_t(R(1u));")


def texture_ops():
    def tex(name, *exprs, tol=0.012, pre=""):
        op(name, *[f"fb({e}.{c})" for e in exprs for c in "xyzw"], tol=tol, uniform=False, pre="vec2 p = vec2(U(0u), U(1u)) * 0.8 + 0.1; vec3 q = vec3(p, U(2u) * 0.8 + 0.1); vec3 dir = vec3(F(0u), F(1u), F(2u)); " + pre)
    whole = "ivec2 c = ivec2(R(0u) & 31u, R(1u) & 31u);"
    tex("textureLod 2D", "textureLod(t2, p, 0.0)", "textureLod(t2, p, 2.0)", "textureLod(t2, p, 3.4)")
    tex("textureLod 2D wrapped", "textureLod(t2, p + vec2(S(0u), S(1u)), 0.0)", tol=0.03)
    tex("textureLod 2D offset", "textureLodOffset(t2, p, 1.0, ivec2(1, -2))")
    tex("textureLod array", "textureLod(ta, vec3(p, float(R(0u) & 3u)), 0.0)", "textureLod(ta, vec3(p, float(R(0u) & 7u)), 1.0)", tol=1e-6)
    tex("textureLod 3D", "textureLod(t3, q, 0.0)")
    tex("textureLod cube", "textureLod(tc, dir, 0.0)", "textureLod(tc, dir, 1.5)", tol=0.05)
    tex("textureLod cube array", "textureLod(tca, vec4(dir, float(R(3u) & 1u)), 0.0)", tol=0.05)
    tex("textureGrad 2D", "textureGrad(t2, p, vec2(0.05, 0.0), vec2(0.0, 0.05))", "textureGrad(t2, p, vec2(0.125, 0.0), vec2(0.0, 0.125))", tol=0.03)
    tex("texture without derivatives", "texture(t2, p)")
    tex("texelFetch 2D", "texelFetch(t2, c, 0)", "texelFetch(t2, c >> 2, int(R(2u) % 3u))", tol=1e-6, pre=whole)
    tex("texelFetch array", "texelFetch(ta, ivec3(c, int(R(2u) & 3u)), 0)", tol=1e-6, pre=whole)
    tex("texelFetch 3D", "texelFetch(t3, ivec3(c >> 1, int(R(2u) & 15u)), 0)", tol=1e-6, pre=whole)
    tex("textureGather", "textureGather(t2, (vec2(c) + 1.0) / 64.0, 0)", "textureGather(t2, (vec2(c) + 1.0) / 64.0, 1)", tol=1e-6, pre=whole)
    tex("textureGather array", "textureGather(ta, vec3((vec2(c) + 1.0) / 32.0, float(R(2u) & 3u)), 3)", tol=1e-6, pre=whole)
    tex("textureGatherOffsets", "textureGatherOffset(t2, (vec2(c) + 1.0) / 64.0, ivec2(int(R(2u) & 7u) - 4, 2), 1)", tol=1e-6, pre=whole)
    tex("textureGather cube", "textureGather(tc, dir, 2)", tol=1e-6)
    op("shadow lod", "fb(textureLod(ts, vec3((vec2(c) + 0.5) / 32.0, U(2u)), 0.0))", "fb(textureGrad(ts, vec3((vec2(c) + 0.5) / 32.0, U(3u)), vec2(0.0), vec2(0.0)))", pre=whole, uniform=False)
    op("shadow array", "fb(textureLod(tsa, vec4((vec2(c) + 0.5) / 32.0, float(R(2u) & 3u), U(2u)), 0.0))", pre=whole, uniform=False)
    op("shadow gather", *[f"fb(textureGather(ts, (vec2(c) + 1.0) / 32.0, U(2u)).{k})" for k in "xyzw"], pre=whole, uniform=False)
    op("texelFetch uint", "texelFetch(tu, c, 0).x", pre=whole)
    op("texture sizes", "uint(textureSize(t2, int(n % 7u)).x)", "uint(textureSize(ta, 1).z)", "uint(textureSize(t3, 0).z)", "uint(textureSize(tca, 0).z)", "uint(textureSize(tc, 2).y)", "uint(textureQueryLevels(t2))", "uint(imageSize(i3).z)")
    op("shader picks the texture", "fb(((R(3u) & 1u) == 0u ? texelFetch(t2, c, 0) : texelFetch(ta, ivec3(c, 2), 0)).y)", tol=1e-6, pre=whole)


def image_ops():
    whole = "uint t = gl_WorkGroupID.x * 64u + gl_LocalInvocationIndex, n = t; ivec2 c = ivec2(t & 31u, t >> 5);"
    add("imageLoad", f"void main() {{ {whole} o[t * 3u] = imageLoad(iu, c).x; o[t * 3u + 1u] = fb(imageLoad(ic, c).x); o[t * 3u + 2u] = imageLoad(i3, ivec3(t & 7u, t >> 3 & 7u, t >> 6)).x; }}\n", 768, 1e-6)
    wait = "memoryBarrierImage(); barrier();"
    turn = "uint q = gl_WorkGroupID.x * 64u + (gl_LocalInvocationIndex ^ 37u); ivec2 e = ivec2(q & 31u, q >> 5);"
    add("imageStore uint", f"void main() {{ {whole} {turn} imageStore(iu, c, uvec4(R(0u))); {wait} o[t] = imageLoad(iu, e).x; }}\n", 256)
    add("imageStore rgba8", f"void main() {{ {whole} {turn} imageStore(ic, c, vec4(U(0u), U(1u), F(0u), U(3u))); {wait} vec4 v = imageLoad(ic, e); o[t] = fb(v.x); o[t + 256u] = fb(v.z); o[t + 512u] = fb(v.w); }}\n", 768, 1e-6)
    add("imageStore 3D", f"void main() {{ {whole} {turn} imageStore(i3, ivec3(t & 7u, t >> 3 & 7u, t >> 6), uvec4(R(0u))); {wait} o[t] = imageLoad(i3, ivec3(q & 7u, q >> 3 & 7u, q >> 6)).x; }}\n", 256)
    for f in ("Add", "Min", "Max", "And", "Or", "Xor"):
        add(f"imageAtomic{f}", f"void main() {{ {whole} ivec2 w = ivec2(gl_LocalInvocationIndex >> 3, gl_WorkGroupID.x); imageAtomic{f}(iu, w, R(0u)); {wait} o[t] = imageLoad(iu, w).x; }}\n", 256)


def memory_ops():
    t = "uint t = gl_WorkGroupID.x * 64u + gl_LocalInvocationIndex, n = t, w = gl_LocalInvocationIndex >> 3;"
    for f, x in (("Add", "0u"), ("Min", "~0u"), ("Max", "0u"), ("And", "~0u"), ("Or", "0u"), ("Xor", "0u")):
        add(f"buffer atomic{f}", f"void main() {{ {t} if (w * 8u == gl_LocalInvocationIndex) o[gl_WorkGroupID.x * 8u + w] = {x}; memoryBarrierBuffer(); barrier(); atomic{f}(o[gl_WorkGroupID.x * 8u + w], R(0u)); }}\n", 32)
        add(f"shared atomic{f}", f"shared uint s[8]; void main() {{ {t} if (w * 8u == gl_LocalInvocationIndex) s[w] = {x}; memoryBarrierShared(); barrier(); atomic{f}(s[w], R(0u)); memoryBarrierShared(); barrier(); o[t] = s[w]; }}\n", 256)
    add("atomics that return", f"shared uint s; void main() {{ {t} if (gl_LocalInvocationIndex == 0u) {{ s = 0u; o[256u + gl_WorkGroupID.x] = 0u; }} memoryBarrier(); barrier(); uint a = atomicAdd(s, 1u), e = atomicAdd(o[256u + gl_WorkGroupID.x], 2u); barrier(); uint sum = 0u; atomicAdd(s, a * a + e); memoryBarrierShared(); barrier(); o[t] = s; }}\n", 260)
    add("compare and swap", f"shared uint s; void main() {{ {t} if (gl_LocalInvocationIndex == 0u) s = 0u; memoryBarrierShared(); barrier(); uint seen = s; for (;;) {{ uint was = atomicCompSwap(s, seen, seen + S(0u)); if (was == seen) break; seen = was; }} memoryBarrierShared(); barrier(); o[t] = s; }}\n", 256)
    add("shared array", f"shared uvec4 s[64]; void main() {{ {t} uint l = gl_LocalInvocationIndex; s[l] = uvec4(R(0u), R(1u), R(2u), l); memoryBarrierShared(); barrier(); uvec4 v = s[(l * 13u + 5u) & 63u]; o[t] = v.x ^ v.w; o[t + 256u] = v.y; o[t + 512u] = v.z; }}\n", 768)
    add("shared floats and bytes", f"shared float f[128]; shared uint8_t y[64]; shared uint16_t h[64]; void main() {{ {t} uint l = gl_LocalInvocationIndex; f[l] = F(0u); f[l + 64u] = U(0u); y[l] = uint8_t(R(0u)); h[l] = uint16_t(R(1u)); memoryBarrierShared(); barrier(); uint k = l ^ 21u; o[t] = fb(f[k] + f[k + 64u]); o[t + 256u] = uint(y[k]) << 16 | uint(h[k]); }}\n", 512, 2e-6)
    add("buffer vectors", f"void main() {{ {t} uint a = (n * 5u) & 1020u; uvec4 v = uvec4(i[a], i[a + 1u], i[a + 2u], i[a + 3u]); o[t * 4u] = v.w; o[t * 4u + 1u] = v.z; o[t * 4u + 2u] = v.y; o[t * 4u + 3u] = v.x; }}\n", 1024)
    add("constants by index", f"void main() {{ {t} o[t * 2u] = u[R(0u) & 255u][R(1u) & 3u]; o[t * 2u + 1u] = u[t & 255u].z ^ u[3].y; }}\n", 512)
    add("constants by group index", f"void main() {{ {t} uvec4 a = u[gl_WorkGroupID.x * 3u + 1u]; o[t] = a[t & 3u] + u[gl_WorkGroupID.x][2]; }}\n", 256)
    add("group and thread numbers", "void main() { uvec3 g = gl_GlobalInvocationID; uint t = (g.x + g.y * 128u + g.z * 256u); o[t] = gl_WorkGroupID.x | gl_WorkGroupID.y << 4 | gl_WorkGroupID.z << 8 | gl_LocalInvocationID.x << 12 | gl_LocalInvocationIndex << 20; o[t + 512u] = gl_NumWorkGroups.x | gl_NumWorkGroups.y << 8 | gl_NumWorkGroups.z << 16; }\n", 1024, groups=(2, 2, 2))


def control_flow():
    t = "uint t = gl_WorkGroupID.x * 64u + gl_LocalInvocationIndex, n = t;"
    add("loop with break", f"void main() {{ {t} uint x = R(0u), k = 0u; while (x != 1u && k < 90u) {{ if ((x & 1u) == 0u) x >>= 1; else {{ x = x * 3u + 1u; if (x > 0xf0000000u) break; }} k++; }} o[t] = k; o[t + 256u] = x; }}\n", 512)
    add("nested loops", f"void main() {{ {t} uint a = 0u; for (uint j = 0u; j < (R(0u) & 15u); j++) {{ for (uint k = j; k < 12u; k++) {{ if (((R(1u) >> k) & 1u) != 0u) continue; a = a * 5u + k; if (a > 100000u) break; }} a ^= j; }} o[t] = a; }}\n", 256)
    add("switch", f"void main() {{ {t} uint a = R(0u); switch (R(1u) & 7u) {{ case 0u: a += 5u; break; case 1u: a ^= R(2u); case 2u: a *= 3u; break; case 5u: a = ~a; break; case 6u: a = 0u; default: a -= 1u; }} o[t] = a; }}\n", 256)
    add("early return", f"void main() {{ {t} o[t] = 7u; if ((R(0u) & 3u) == 1u) return; o[t] = R(1u); if (F(0u) > 0.0) {{ if (F(1u) > 0.0) return; o[t] += 1u; }} o[t] ^= 0x55u; }}\n", 256)
    add("values across branches", f"void main() {{ {t} float a = F(0u), c = F(1u); if (a < c) {{ a = c * 2.0; c = F(2u); }} else if (c < 0.0) {{ c = -c; }} vec2 v = a > 4.0 ? vec2(a, c) : vec2(c, a); o[t] = fb(v.x); o[t + 256u] = fb(v.y); }}\n", 512, 2e-6)
    add("indexed private array", f"void main() {{ {t} uint a[24]; for (uint k = 0u; k < 24u; k++) a[k] = R(k); for (uint k = 0u; k < 24u; k++) {{ uint j = a[k] % 24u; uint x = a[j]; a[j] = a[k] + 1u; a[k] = x; }} uint h = 0u; for (uint k = 0u; k < 24u; k++) h = h * 31u + a[k]; o[t] = h; }}\n", 256)
    add("scratch memory", f"void main() {{ {t} uint a[256]; for (uint k = 0u; k < 256u; k++) a[k] = i[1024u + ((t + k) & 1023u)]; for (uint k = 0u; k < 256u; k++) {{ uint j = a[k] & 255u; uint x = a[j]; a[j] = a[k]; a[k] = x; }} uint h = 0u; for (uint k = 0u; k < 256u; k++) h = h * 31u + a[k]; o[t] = h; }}\n", 256)
    add("scratch, many groups", f"void main() {{ {t} uint a[200]; for (uint k = 0u; k < 200u; k++) a[k] = i[1024u + ((t * 3u + k) & 1023u)]; for (uint r = 0u; r < 4u; r++) for (uint k = 0u; k < 200u; k++) {{ uint j = a[k] % 200u; uint x = a[j]; a[j] = a[k] + r; a[k] = x; }} uint h = 0u; for (uint k = 0u; k < 200u; k++) h = h * 31u + a[k]; o[t] = h; }}\n", 65536, groups=(1024, 1, 1))
    add("table in the code", f"const uint T[37] = uint[]({', '.join(str(k * k * 7919 % 100003) + 'u' for k in range(37))}); void main() {{ {t} o[t] = T[R(0u) % 37u] + T[t % 37u]; }}\n", 256)
    # More values alive at once than 128 registers hold: the second half of the registers in wave64.
    n = 168
    load = " ".join(f"float v{k} = uintBitsToFloat(i[(t * 3u + {k * 5}u) & 1023u]);" for k in range(n))
    use = " ".join(f"s = fma(s, 0.75, v{(k * 59) % n} * v{(k * 23 + 7) % n});" for k in range(n))
    add("more than 128 registers", f"void main() {{ {t} {load} barrier(); float s = 0.0; {use} for (uint k = 0u; k < 3u; k++) {{ {use} }} o[t] = fb(s); }}\n", 256, 1e-3)
    n = 300
    load = " ".join(f"uint v{k} = i[1024u + ((t * 3u + {k * 5}u) & 1023u)];" for k in range(n))
    use = " ".join(f"s = s * 31u + (v{(k * 59) % n} ^ v{(k * 23 + 7) % n});" for k in range(n))
    add("registers spilled to scratch", f"void main() {{ {t} {load} barrier(); uint s = 0u; for (uint k = 0u; k < 3u; k++) {{ {use} }} o[t] = s; }}\n", 256)


def subgroup_ops():
    """32 threads each. The reference does the same with shared memory, since the reference device has other sizes."""
    t = "uint l = gl_LocalInvocationIndex, t = gl_WorkGroupID.x * 64u + l, n = t, first = l & 32u, me = l & 31u;"
    use = "uint l = gl_SubgroupID * 32u + gl_SubgroupInvocationID, t = gl_WorkGroupID.x * 64u + l, n = t, first = l & 32u, me = l & 31u;"

    def sub(name, value, expr, start, step, out="r"):
        ref = f"shared uint s[64]; void main() {{ {t} s[l] = {value}; memoryBarrierShared(); barrier(); uint r = {start}; for (uint k = 0u; k < 32u; k++) {{ uint x = s[first + k]; {step} }} o[t] = {out}; }}\n"
        add(name, f"void main() {{ {use} uint v = {value}; o[t] = {expr}; }}\n", 256, ref=ref, wave=32)
    for v, vn in (("R(0u)", ""), ("i[1024u + gl_WorkGroupID.x]", " uniform")):
        sub("subgroupAdd" + vn, v, "subgroupAdd(v)", "0u", "r += x;")
        sub("subgroupMin" + vn, v, "subgroupMin(v)", "~0u", "r = min(r, x);")
        sub("subgroupMax" + vn, v, "subgroupMax(v)", "0u", "r = max(r, x);")
    sub("subgroupAnd subgroupOr", "R(0u) | 0x00f0f000u", "subgroupAnd(v) ^ subgroupOr(v & 0xffffu)", "~0u", "r &= x; q |= x & 0xffffu;", "r ^ q")
    TESTS[-1]["ref"] = TESTS[-1]["ref"].replace("uint r = ~0u;", "uint r = ~0u, q = 0u;")
    sub("subgroupExclusiveAdd", "R(0u)", "subgroupExclusiveAdd(v)", "0u", "if (k < me) r += x;")
    sub("subgroupInclusiveAdd", "R(0u)", "subgroupInclusiveAdd(v)", "0u", "if (k <= me) r += x;")
    sub("subgroupAll", "b(R(0u) < 0xf0000000u)", "b(subgroupAll(v != 0u))", "1u", "r &= x;")
    sub("subgroupAny", "b(R(0u) > 0xf8000000u)", "b(subgroupAny(v != 0u))", "0u", "r |= x;")
    sub("subgroupAllEqual", "R(0u) >> 31 & gl_WorkGroupID.x", "b(subgroupAllEqual(v))", "1u", "r &= b(x == s[first]);")
    sub("subgroupBallot", "R(0u) & 1u", "subgroupBallot(v != 0u).x", "0u", "r |= x << k;")
    sub("subgroupBallot words", "R(0u) & 1u", "subgroupBallot(v != 0u).y | subgroupBallot(true).x", "~0u", "")
    sub("bits below mine", "R(0u) & 1u", "uint(bitCount(subgroupBallot(v != 0u).x & gl_SubgroupLtMask.x))", "0u", "if (k < me) r += x;")
    sub("subgroupBroadcastFirst", "R(0u)", "subgroupBroadcastFirst(v)", "s[first]", "")
    sub("subgroupBroadcast", "R(0u)", "subgroupBroadcast(v, 19u)", "s[first + 19u]", "")
    sub("subgroupShuffle", "R(0u)", "subgroupShuffle(v, (me * 7u + 3u) & 31u)", "s[first + ((me * 7u + 3u) & 31u)]", "")
    sub("subgroupShuffle by data", "R(0u)", "subgroupShuffle(v, R(1u) & 31u)", "s[first + (R(1u) & 31u)]", "")
    sub("subgroupShuffle group", "R(0u)", "subgroupShuffle(v, gl_WorkGroupID.x * 5u + 1u)", "s[first + gl_WorkGroupID.x * 5u + 1u]", "")
    sub("subgroup in a branch", "R(0u)", "(v & 1u) == 0u ? subgroupAdd(v) : subgroupMax(v)", "0u", "if (((x ^ s[l]) & 1u) == 0u) r = (s[l] & 1u) == 0u ? r + x : max(r, x);")
    sub("subgroup numbers", "0u", "gl_SubgroupSize | gl_SubgroupInvocationID << 8 | gl_NumSubgroups << 16", "32u | me << 8 | 2u << 16", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "build/compute")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    for f in (scalar_ops, texture_ops, image_ops, memory_ops, control_flow, subgroup_ops):
        f()
    if a.list:
        return print(*[f"{k + 1} {t['name']}" for k, t in enumerate(TESTS)], sep="\n")
    work = a.out / "work"
    work.mkdir(parents=True, exist_ok=True)

    def glslang(job):
        path, text = job
        if not (path.exists() and path.read_text() == text and path.with_suffix(".spv").exists()):
            path.write_text(text)
            p = subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3", "-o", path.with_suffix(".spv"), path], capture_output=True, text=True)
            if p.returncode:
                path.unlink()
                raise SystemExit(f"{path}: {p.stdout}")
    jobs = [(work / f"{k + 1:03}{kind}.comp", t[key]) for k, t in enumerate(TESTS) for kind, key in (("", "glsl"), ("ref", "ref")) if t[key]]
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(glslang, jobs))
    lines = "".join(f"in {work}/{k + 1:03}.spv\nout {work}/{k + 1:03}.agcsh\nstage cs\nend\n" for k in range(len(TESTS)))
    p = subprocess.run([ROOT / "build/shaderc/pdirect-cc", "-j", "12", "-"], input=lines, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(p.stdout + p.stderr)

    # probes/shaders.c, step `culling`: one vertex shader with and without culling in the shader
    for name in ("cull.vert", "cull.frag"):
        subprocess.run(["glslangValidator", "-V", "--quiet", "--target-env", "vulkan1.3", "-o", work / f"{name}.spv", Path(__file__).with_name(name)], check=True)
    cull = "".join(f"in {work}/cull.{src}.spv\nout {a.out}/{out}.agcsh\nstage {stage}\n{extra}end\n" for src, out, stage, extra in (
        ("vert", "cull_off", "vs", ""), ("vert", "cull_on", "vs", "cull 1\n"), ("frag", "cull_ps", "fs", "color_format 4\n")))
    subprocess.run([ROOT / "build/shaderc/pdirect-cc", "-"], input=cull, text=True, check=True, stdout=subprocess.DEVNULL)

    head, record = struct.Struct("<4I"), struct.Struct("<40s5I I3I I f I 4I")
    blob, records = bytearray(head.size + record.size * len(TESTS)), []

    def put(data, align):
        while len(blob) % align:
            blob.append(0)
        at = len(blob)
        blob.extend(data)
        return at
    for k, t in enumerate(TESTS):
        spv, sh = ((work / f"{k + 1:03}{s}").read_bytes() for s in ("ref.spv" if t["ref"] else ".spv", ".agcsh"))
        if t["wave"] and sh[30] != t["wave"]:
            raise SystemExit(f"{t['name']}: compiled for {sh[30]} threads")
        records.append(record.pack(t["name"].encode(), put(spv, 4), len(spv), put(sh, 256), len(sh), put(bytes(4 * t["words"]), 4), t["words"], *t["groups"],
                                   *((2, 0) if t["tol"] == "halves" else (t["tol"] is not None, t["tol"] or 0)), t["wave"], 0, 0, 0, 0))
    blob[head.size:head.size + record.size * len(TESTS)] = b"".join(records)
    head.pack_into(blob, 0, 0x504D4350, len(TESTS), head.size, len(blob))
    scratch = next(k for k, t in enumerate(TESTS) if t["name"] == "scratch memory")
    (a.out / "scratch.agcsh").write_bytes((work / f"{scratch + 1:03}.agcsh").read_bytes())       # for tests/host/test_core.c
    out = a.out / "compute.bin"
    out.write_bytes(blob)
    subprocess.run([a.out / "vk_compute", out], check=True)
    print(f"{out}: {len(TESTS)} tests, {len(blob) >> 10} KiB")


if __name__ == "__main__":
    main()
