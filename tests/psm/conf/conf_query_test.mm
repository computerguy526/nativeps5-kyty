// psm-src: tests/psm/conf/conf_host.mm
// Occlusion queries (conf_query_cases.h), each clear recorded as it comes.
#include "conf/conf_query_cases.h"

PSM_TEST(query_answers_after_their_clear) { answers_after_their_clear(); }
PSM_TEST(query_answers_of_every_frame) { answers_of_every_frame(); }
PSM_TEST(query_cleared_stays_cleared) { cleared_stays_cleared(); }
PSM_TEST(query_answers_alone) { answers_alone(); }
PSM_TEST(query_answers_between_draws) { answers_between_draws(); }
PSM_TEST(query_answers_of_unaligned_blocks) { answers_of_unaligned_blocks(); }
PSM_TEST(query_thousands) { thousands(); }

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
