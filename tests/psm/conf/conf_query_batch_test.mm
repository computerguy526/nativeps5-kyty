// psm-src: tests/psm/conf/conf_host.mm
// Occlusion queries (conf_query_cases.h), their clears and answers together in one kernel (NPS5_PSM_QUERY_BATCH=1).
#include <cstdlib>

static const bool g_batch = [] { return setenv("NPS5_PSM_QUERY_BATCH", "1", 1) == 0; }();

#include "conf/conf_query_cases.h"

PSM_TEST(query_batch_answers_after_their_clear) { answers_after_their_clear(); }
PSM_TEST(query_batch_answers_of_every_frame) { answers_of_every_frame(); }
PSM_TEST(query_batch_cleared_stays_cleared) { cleared_stays_cleared(); }
PSM_TEST(query_batch_answers_alone) { answers_alone(); }
PSM_TEST(query_batch_answers_between_draws) { answers_between_draws(); }
PSM_TEST(query_batch_answers_of_unaligned_blocks) { answers_of_unaligned_blocks(); }
PSM_TEST(query_batch_thousands) { thousands(); }

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
