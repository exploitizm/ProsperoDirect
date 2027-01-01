#!/bin/sh
# Builds build/mesh/vk_mesh, which draws the mesh probe's scene on a Vulkan driver (Lavapipe unless VK_LIB names another).
set -e
cd "$(dirname "$0")/../.."
mkdir -p build/mesh
${CC:-cc} -std=c11 -O1 -Wall -Wextra -Werror -Wno-missing-field-initializers -Ibuild/shaderc/mesa/include tools/ref/vk_mesh.c -o build/mesh/vk_mesh -ldl
