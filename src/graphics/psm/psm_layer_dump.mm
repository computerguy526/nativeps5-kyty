// psmetal: the layers over the picture as a picture (psm_layer_dump.h). Checks only.

#include "graphics/psm/psm_layer_dump.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_dump_times.h"

#import <AppKit/AppKit.h>

#include <cstdio>
#include <cstdlib>
#include <string>

namespace Libs::Graphics::Psm {

void LayerDumpTick(CAMetalLayer* over) {
	static const char* at = std::getenv("NPS5_PSM_LAYER_DUMP_AT");
	if (at == nullptr || *at == 0 || over == nil) {
		return;
	}
	if (GetCounters().presents.load(std::memory_order_relaxed) == 0) {
		return; // the clock starts at the first picture, as NPS5_PSM_DUMP_AT's does
	}
	static DumpTimes times = [] {
		DumpTimes t;
		t.Init(std::getenv("NPS5_PSM_LAYER_DUMP_AT"), 1, 1);
		return t;
	}();
	static uint64_t tick = 0;
	static const double zero = CACurrentMediaTime();
	const double        now  = CACurrentMediaTime();
	if (!times.Due(++tick, now)) {
		return;
	}
	const CGSize  size  = over.bounds.size;
	const CGFloat scale = over.contentsScale > 0 ? over.contentsScale : 1;
	const size_t  w = static_cast<size_t>(size.width * scale), h = static_cast<size_t>(size.height * scale);
	if (w == 0 || h == 0) {
		return;
	}
	CGColorSpaceRef space = CGColorSpaceCreateDeviceRGB();
	CGContextRef    ctx   = CGBitmapContextCreate(nullptr, w, h, 8, 0, space, kCGImageAlphaPremultipliedLast);
	CGColorSpaceRelease(space);
	if (ctx == nullptr) {
		return;
	}
	CGContextSetRGBFillColor(ctx, 0.35, 0.37, 0.4, 1);
	CGContextFillRect(ctx, CGRectMake(0, 0, w, h));
	CGContextScaleCTM(ctx, scale, scale);
	[over renderInContext:ctx];
	CGImageRef image = CGBitmapContextCreateImage(ctx);
	if (image != nullptr) {
		NSBitmapImageRep* rep  = [[NSBitmapImageRep alloc] initWithCGImage:image];
		NSData*           png  = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
		const char*       dir  = std::getenv("KYTY_DUMP_DIR");
		static int        n    = 0;
		char              name[512];
		std::snprintf(name, sizeof(name), "%s/layers_%d_%.0fs.png", dir != nullptr ? dir : ".", ++n, now - zero);
		[png writeToFile:[NSString stringWithUTF8String:name] atomically:YES];
		std::fprintf(stderr, "[psm] layers: saved %s\n", name);
		CGImageRelease(image);
	}
	CGContextRelease(ctx);
}

} // namespace Libs::Graphics::Psm
