// The slice-end decision (psm_slice.h). Moved verbatim from CommandScheduler::Flush (psm_seam_sync.mm).
#include "graphics/psm/psm_slice.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_runon.h"
#include "graphics/psm/psm_sync.h"

#include <cstdlib>

namespace Libs::Graphics::Psm {

FlushQuestion CurrentFlushQuestion() {
	FlushQuestion q = Sync::FlushState();
	q.pass          = PassOpen();
	q.flip          = Sync::FlipTick() == Sync::CurrentTick();
	return q;
}

uint64_t SliceBacklog() { return BacklogFor(CurrentFlushQuestion()); }

FlushAnswer SliceEnd(bool idle) {
	auto question = CurrentFlushQuestion();
	question.idle = idle;
	const auto answer = AskFlush(question);
	// NPS5_PSM_RUN_ON=1 (off; or turns of 200 frames, "0,1"): not while another queue can run (psm_runon.h).
	static const FlushWord run_on_word {std::getenv("NPS5_PSM_RUN_ON")};
	bool                   go_on = false;
	if (answer == FlushAnswer::Wait && run_on_word.At(GetCounters().presents.load(std::memory_order_relaxed)) != 0) {
		static thread_local RunOn run_on;
		uint64_t                  progress = 0;
		const bool                can_run  = QueuesCanGoOn(progress);
		go_on                              = run_on.GoesOn(can_run, progress);
	}
	if (Sync::TraceOn()) [[unlikely]] {
		Sync::Trace("flush: %s (backlog %llu, pass %d, idle %d)",
		            go_on                         ? "goes on, something can run"
		            : answer == FlushAnswer::Hold ? "held"
		            : answer == FlushAnswer::Wait ? "waits"
		                                          : "commits",
		            static_cast<unsigned long long>(question.backlog), question.pass ? 1 : 0, question.idle ? 1 : 0);
	}
	switch (answer) {
		case FlushAnswer::Hold: Sync::NoteFlushHeld(); return answer;
		case FlushAnswer::Wait:
			if (go_on) {
				Sync::NoteRunOn();
			} else {
				Sync::WaitProgress(100); // new submissions may still join the recording
			}
			return answer;
		case FlushAnswer::Commit: break;
	}
	(void)Sync::Flush(Sync::FlushCause::SliceEnd);
	return answer;
}

} // namespace Libs::Graphics::Psm
