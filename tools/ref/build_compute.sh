#!/bin/sh
# Builds build/compute/vk_compute, which runs the compute tests on a Vulkan driver (Lavapipe unless VK_LIB names another).
# The Vulkan headers are those of the Mesa checkout tools/shaderc/build.py makes.
set -e
cd "$(dirname "$0")/../.."
mkdir -p build/compute
${CC:-cc} -std=c11 -O1 -Wall -Wextra -Werror -Wno-missing-field-initializers -Ibuild/shaderc/mesa/include tools/ref/vk_compute.c -o build/compute/vk_compute -ldl
