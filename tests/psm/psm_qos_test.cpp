// psm_qos: NPS5_PSM_QOS_RT joins psm's threads to the rt governor only with NPS5_QOS_GPU=rt (psm_qos.h).
#include "graphics/psm/psm_qos.h"
#include "psm_test.h"

#include <string>

using namespace Libs::Graphics::Psm;

PSM_TEST(word_and_mode) {
	PSM_CHECK(Qos::ShouldRegister("1", 2));
	PSM_CHECK(!Qos::ShouldRegister("1", 0)); // governor off: nothing
	PSM_CHECK(!Qos::ShouldRegister("1", 1)); // qos mode: the threads are user-interactive already
	PSM_CHECK(!Qos::ShouldRegister(nullptr, 2));
	PSM_CHECK(!Qos::ShouldRegister("0", 2));
	PSM_CHECK(!Qos::ShouldRegister("rt", 2));
	PSM_CHECK(!Qos::ShouldRegister("", 2));
}

PSM_TEST(group_name) {
	PSM_CHECK(std::string(ThreadQos::GroupName(ThreadQos::Group::Psm)) == "PSM");
	PSM_CHECK(ThreadQos::ParseMode(nullptr, "rt") == 2); // the mode the word needs
}

PSM_TEST_MAIN()
