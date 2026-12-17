// Copyright Axelera AI, 2023

#include <gtest/gtest.h>
#include <glib.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "AxVulkanCompute.hpp"

//  ctest's SKIP_RETURN_CODE for the Vulkan sweep. A machine with no Vulkan
//  compute cannot run the CL operators on it at all, so every one of those
//  tests would fail; reporting the run as skipped says that plainly instead,
//  and says why, which a silent pass never would.
constexpr int skip_return_code = 77;

/**
 * @brief Main function for unit test.
 */
int
main(int argc, char **argv)
{
  int ret = -1;
  if (const char *sweep = std::getenv("AX_TEST_VULKAN"); sweep && std::string(sweep) == "1") {
    //  vulkan_compute_available() already answers the whole question: it is
    //  false without a device, and false without any way to turn a generated
    //  kernel into a module.
    if (!ax_utils::vulkan_compute_available()) {
      std::fprintf(stderr, "AX_TEST_VULKAN=1 but Vulkan compute is unavailable: %s\n",
          ax_utils::vulkan_compute_unavailable_reason().c_str());
      return skip_return_code;
    }
  }
  try {
    testing::InitGoogleTest(&argc, argv);
  } catch (...) {
    g_warning("catch 'testing::internal::<unnamed>::ClassUniqueToAlwaysTrue'");
  }

  try {
    ret = RUN_ALL_TESTS();
  } catch (...) {
    g_warning("catch `testing::internal::GoogleTestFailureException`");
  }

  return ret;
}
