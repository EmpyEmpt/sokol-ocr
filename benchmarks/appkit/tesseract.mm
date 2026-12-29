// Resident line reader for the AppKit benchmark. One model load per process.
#include <allheaders.h> // Before Foundation defines the Carbon fract1 macro.
#import <Foundation/Foundation.h>
#include <tesseract/baseapi.h>
#include <iostream>
#include <memory>
#include <string>

using namespace tesseract;

static NSArray *readLines(TessBaseAPI &api) {
    auto output = [NSMutableArray array];
    std::unique_ptr<ResultIterator> it(api.GetIterator());
    if (!it) return output;
    do {
        if (it->Empty(RIL_TEXTLINE)) continue;
        int left, top, right, bottom;
        if (!it->BoundingBox(RIL_TEXTLINE, &left, &top, &right, &bottom)) return nil;
        std::unique_ptr<char[]> raw(it->GetUTF8Text(RIL_TEXTLINE));
        if (!raw) return nil;
        // Tesseract appends a line separator. Preserve all horizontal spacing.
        NSString *text = [[NSString stringWithUTF8String:raw.get()]
            stringByTrimmingCharactersInSet:[NSCharacterSet newlineCharacterSet]];
        if (!text) return nil;
        NSDictionary *rect = @{@"x": @(left), @"y": @(top),
                               @"width": @(right-left), @"height": @(bottom-top)};
        [output addObject:@{@"text": text, @"rect": rect}];
    } while (it->Next(RIL_TEXTLINE));
    return output;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const std::string mode(argv[2]);
    if (mode != "3" && mode != "11") return 2;
    TessBaseAPI api;
    if (api.Init(argv[1], "eng", OEM_DEFAULT) != 0) return 3;
    api.SetPageSegMode(mode == "3" ? PSM_AUTO : PSM_SPARSE_TEXT);

    std::string line;
    while (std::getline(std::cin, line)) {
        @autoreleasepool {
            NSData *data = [NSData dataWithBytes:line.data() length:line.size()];
            NSDictionary *req = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            if (!req[@"id"] || ![req[@"reset"] boolValue] || !req[@"path"]) return 4;
            Pix *pix = pixRead([req[@"path"] fileSystemRepresentation]);
            if (!pix) return 5;
            const int w = pixGetWidth(pix), h = pixGetHeight(pix);
            api.SetImage(pix);
            pixDestroy(&pix);
            if (api.Recognize(nullptr) != 0) return 6;
            NSArray *lines = readLines(api);
            if (!lines) return 7;
            api.Clear();
            api.ClearAdaptiveClassifier();
            NSDictionary *reply = @{@"id": req[@"id"], @"backend": @"tesseract",
                                    @"width": @(w), @"height": @(h), @"lines": lines};
            NSData *bytes = [NSJSONSerialization dataWithJSONObject:reply options:0 error:nil];
            if (!bytes) return 8;
            std::cout.write(static_cast<const char *>(bytes.bytes), bytes.length) << std::endl;
        }
    }
}
