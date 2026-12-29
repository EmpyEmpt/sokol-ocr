// swift tools/render_samples.swift /tmp/sokol-samples
// Independent manual review fixtures. Keep these screens and labels out of training.
import AppKit

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
guard CommandLine.arguments.count == 2 else {
    fputs("Usage: swift tools/render_samples.swift OUTPUT_DIRECTORY\n", stderr)
    exit(2)
}
let output = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)

func rgb(_ hex: Int) -> NSColor {
    NSColor(srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat(hex >> 8 & 255) / 255,
            blue: CGFloat(hex & 255) / 255, alpha: 1)
}

func box(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat,
         _ color: NSColor, _ radius: CGFloat = 0) {
    color.setFill()
    NSBezierPath(roundedRect: NSRect(x: x, y: y, width: w, height: h),
                 xRadius: radius, yRadius: radius).fill()
}

func icon(_ name: String, _ x: CGFloat, _ y: CGFloat, _ size: CGFloat, _ color: NSColor) {
    let style = NSImage.SymbolConfiguration(pointSize: size, weight: .regular)
        .applying(.init(paletteColors: [color]))
    guard let image = NSImage(systemSymbolName: name, accessibilityDescription: nil)?
        .withSymbolConfiguration(style) else { fatalError("Missing symbol \(name)") }
    let factor = size / max(image.size.width, image.size.height)
    let w = factor * image.size.width, h = factor * image.size.height
    image.draw(in: NSRect(x: x + (size-w)/2, y: y + (size-h)/2, width: w, height: h),
               from: .zero, operation: .sourceOver, fraction: 1, respectFlipped: true, hints: nil)
}

// No windows or screen capture. NSCell uses the view's orientation when drawing.
final class Sheet: NSView {
    override var isFlipped: Bool { true }
    var labels = "x\ty\twidth\theight\ttext\n"
    var scale: CGFloat = 1

    func record(_ text: String, _ rect: NSRect) {
        let r = rect.applying(.init(scaleX: scale, y: scale)).integral
        labels += "\(Int(r.minX))\t\(Int(r.minY))\t\(Int(r.width))\t\(Int(r.height))\t\(text)\n"
    }

    @discardableResult
    func text(_ value: String, _ x: CGFloat, _ y: CGFloat, _ size: CGFloat = 13,
              _ color: NSColor = .labelColor, _ weight: NSFont.Weight = .regular,
              font: NSFont? = nil, align: NSTextAlignment = .left,
              ink: [(String, NSColor)] = []) -> CGFloat {
        let line = NSMutableAttributedString(string: value, attributes: [
            .font: font ?? NSFont.systemFont(ofSize: size, weight: weight),
            .foregroundColor: color
        ])
        for (token, tint) in ink {
            let span = (value as NSString).range(of: token)
            if span.location != NSNotFound { line.addAttribute(.foregroundColor, value: tint, range: span) }
        }
        let extent = line.size()
        let offset = align == .right ? extent.width : align == .center ? extent.width / 2 : 0
        let point = NSPoint(x: x - offset, y: y)
        line.draw(at: point)
        record(value, NSRect(origin: point, size: extent))
        return point.x + extent.width
    }

    func control(_ button: NSButton, _ x: CGFloat, _ y: CGFloat, _ width: CGFloat,
                 primary: Bool = false) {
        if primary {
            button.keyEquivalent = "\r"
            button.bezelColor = .systemBlue
        }
        button.frame = NSRect(x: x, y: y, width: width, height: 32)
        addSubview(button)
        let cell = button.cell!
        cell.draw(withFrame: button.frame, in: self)
        record(button.title, cell.titleRect(forBounds: button.bounds).offsetBy(dx: x, dy: y))
    }

    func lights(_ y: CGFloat) {
        for (i, color) in [0xff6058, 0xffbd44, 0x28c840].enumerated() {
            box(15 + CGFloat(i * 20), y, 12, 12, rgb(color), 6)
        }
    }
}

func screen(_ name: String, _ width: Int, _ height: Int, scale: Int,
            dark: Bool = false, draw: (Sheet) -> Void) throws {
    let sheet = Sheet(frame: NSRect(x: 0, y: 0, width: width, height: height))
    sheet.scale = CGFloat(scale)
    sheet.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
    let ctx = CGContext(data: nil, width: width * scale, height: height * scale,
                        bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.translateBy(x: 0, y: CGFloat(height * scale))
    ctx.scaleBy(x: sheet.scale, y: -sheet.scale)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(cgContext: ctx, flipped: true)
    sheet.effectiveAppearance.performAsCurrentDrawingAppearance { draw(sheet) }
    NSGraphicsContext.restoreGraphicsState()
    let base = output.appendingPathComponent("\(name)-\(scale)x")
    let bitmap = NSBitmapImageRep(cgImage: ctx.makeImage()!)
    try bitmap.representation(using: .png, properties: [:])!.write(to: base.appendingPathExtension("png"))
    try sheet.labels.write(to: base.appendingPathExtension("tsv"), atomically: true, encoding: .utf8)
}

try screen("replace", 448, 182, scale: 2) { s in
    box(0, 0, 448, 182, rgb(0xf6f6f7))
    icon("doc.on.doc.fill", 22, 23, 45, .systemBlue)
    s.text("Заменить «Озёра (финал).pdf»?", 84, 22, 15, .labelColor, .bold)
    s.text("Файл с таким именем уже есть в папке «Печать».", 84, 50)
    s.text("При замене прежняя версия будет удалена.", 84, 68)
    s.control(NSButton(checkboxWithTitle: "Применить ко всем конфликтам", target: nil, action: nil),
              84, 91, 320)
    s.control(NSButton(title: "Отмена", target: nil, action: nil), 87, 131, 90)
    s.control(NSButton(title: "Оставить оба", target: nil, action: nil), 185, 131, 124)
    s.control(NSButton(title: "Заменить", target: nil, action: nil), 317, 131, 108, primary: true)
}

try screen("console", 648, 232, scale: 1, dark: true) { s in
    box(0, 0, 648, 232, rgb(0x15181c))
    box(0, 0, 648, 32, rgb(0x313236))
    s.lights(10)
    s.text("fieldbook — zsh — 80×11", 324, 8, 13, .labelColor, .semibold, align: .center)
    let fg = rgb(0xe4e7ef), prompt = rgb(0x80bcff), plus = rgb(0x92d6a5), minus = rgb(0xff8481)
    let font = NSFont(name: "Menlo", size: 13)!
    func row(_ n: Int, _ line: String, _ ink: [(String, NSColor)] = [], indent: Int = 0) {
        s.text(line, 9 + CGFloat(indent) * font.maximumAdvancement.width, 40 + CGFloat(n * 17),
               13, fg, font: font, ink: ink)
    }
    row(0, "fieldbook % git status --short --branch", [("fieldbook %", prompt)])
    row(1, "## map-legend...origin/map-legend", [("map-legend", plus), ("origin/map-legend", minus)])
    row(2, "M Sources/Map/Legend.swift", [("M", minus)], indent: 1)
    row(3, "?? Notes/проверка.txt", [("??", minus)])
    row(4, "fieldbook % git diff --stat", [("fieldbook %", prompt)])
    row(5, "Sources/Map/Legend.swift | 18 ++++++++++++------", [("++++++++++++", plus), ("------", minus)], indent: 1)
    row(6, "1 file changed, 12 insertions(+), 6 deletions(-)", [], indent: 1)
    row(7, "fieldbook % pwd", [("fieldbook %", prompt)])
    row(8, "/Volumes/Atlas/fieldbook")
    let end = s.text("fieldbook %", 9, 193, 13, prompt, font: font)
    box(end + 8, 193, 8, 16, rgb(0xbcc4cc))
}

try screen("editor", 634, 352, scale: 2, dark: true) { s in
    let fg = rgb(0xe4e5e9), muted = rgb(0x8e96a4), keyword = rgb(0xff83bc)
    let type = rgb(0x86d9db), literal = rgb(0xffa180), funcName = rgb(0xbca7fc)
    box(0, 0, 634, 352, rgb(0x1d1f24))
    box(0, 0, 634, 37, rgb(0x32353a))
    s.lights(12)
    icon("swift", 246, 10, 16, .systemOrange)
    s.text("Survey.swift", 268, 10, 13, fg, .semibold)
    box(0, 37, 45, 287, rgb(0x22242a))
    let mono = NSFont.monospacedSystemFont(ofSize: 13.5, weight: .regular)
    func code(_ n: Int, _ indent: Int, _ value: String, _ ink: [(String, NSColor)] = []) {
        let y = CGFloat(52 + (n-1)*21)
        if n == 9 { box(45, y - 2, 589, 21, rgb(0x30374a)) }
        s.text(String(n), 34, y + 1, 12, n == 9 ? fg : muted,
               font: .monospacedDigitSystemFont(ofSize: 12, weight: .regular), align: .right)
        if !value.isEmpty { s.text(value, 60 + CGFloat(indent * 32), y, 13.5, fg, font: mono, ink: ink) }
    }
    code(1, 0, "import Foundation", [("import", keyword)])
    code(2, 0, "")
    code(3, 0, "struct SurveyPoint {", [("struct", keyword), ("SurveyPoint", type)])
    code(4, 1, "let name: String", [("let", keyword), ("String", type)])
    code(5, 1, "let altitude: Int?", [("let", keyword), ("Int", type)])
    code(6, 0, "")
    code(7, 1, "var caption: String {", [("var", keyword), ("String", type)])
    code(8, 2, "guard let altitude else {", [("guard let", keyword), ("else", keyword)])
    code(9, 3, #"return "Высота не указана""#, [("return", keyword), (#""Высота не указана""#, literal)])
    code(10, 2, "}")
    code(11, 2, #"return "\(name): \(altitude) м""#, [("return", keyword), ("name", funcName), ("altitude", funcName)])
    code(12, 1, "}")
    code(13, 0, "}")
    box(0, 324, 634, 28, rgb(0x303237))
    s.text("Swift", 14, 330, 12, fg)
    s.text("Line 9, Column 13", 387, 330, 12, fg)
    s.text("Spaces: 4", 508, 330, 12, fg)
    s.text("UTF-8", 583, 330, 12, fg)
}

try screen("directory", 879, 354, scale: 1) { s in
    let secondary = rgb(0x65666a), subtle = rgb(0x888a90), blue = rgb(0x087df3)
    box(0, 0, 879, 354, .white)
    box(0, 0, 168, 354, rgb(0xececf0))
    box(167, 0, 1, 354, rgb(0xdadade))
    s.lights(17)
    s.text("Избранное", 18, 54, 11, secondary, .semibold)
    let places = [("clock", "Недавние"), ("desktopcomputer", "Рабочий стол"),
                  ("doc", "Документы"), ("arrow.down.circle", "Загрузки"),
                  ("folder", "Экспедиция"), ("photo", "Изображения")]
    for (i, (symbol, place)) in places.enumerated() {
        let y = CGFloat(78 + i * 27)
        if i == 4 { box(9, y - 5, 149, 26, rgb(0xd5d6dc), 6) }
        icon(symbol, 18, y, 16, blue)
        s.text(place, 40, y)
    }
    s.text("Места", 18, 253, 11, secondary, .semibold)
    icon("externaldrive", 18, 277, 16, secondary)
    s.text("Atlas SSD", 40, 277)
    icon("eject", 136, 279, 13, secondary)
    icon("network", 18, 304, 16, blue)
    s.text("Сеть", 40, 304)
    icon("chevron.left", 184, 15, 17, secondary)
    icon("chevron.right", 216, 15, 17, .lightGray)
    s.text("Экспедиция", 252, 13, 16, .labelColor, .bold)
    for (i, name) in ["list.bullet", "square.and.arrow.up", "tag", "ellipsis.circle", "magnifyingglass"].enumerated() {
        icon(name, 656 + CGFloat(i * 43), 13, 20, secondary)
    }
    box(168, 46, 711, 1, rgb(0xe3e3e5))
    s.text("Имя", 198, 53, 11, secondary, .medium)
    s.text("Дата изменения", 452, 53, 11, secondary, .semibold)
    icon("chevron.down", 600, 55, 11, secondary)
    s.text("Размер", 694, 53, 11, secondary, .medium, align: .right)
    s.text("Тип", 720, 53, 11, secondary, .medium)
    for x: CGFloat in [440, 620, 708] { box(x, 53, 1, 14, rgb(0xd9d9dd)) }
    box(168, 72, 711, 1, rgb(0xe3e3e5))
    let files = [
        ("folder.fill", "Панорамы", "Сегодня, 17:26", "—", "Папка"),
        ("doc.richtext", "Полевой журнал 2026.rtf", "Сегодня, 16:08", "94 КБ", "Документ RTF"),
        ("map", "North Ridge (v3).gpx", "Сегодня, 09:44", "2,1 МБ", "Файл GPX"),
        ("waveform", "ручей_02.aif", "Вчера, 23:57", "38,5 МБ", "Аудиофайл AIFF"),
        ("photo", "IMG_8042.HEIC", "Вчера, 18:20", "4,8 МБ", "Изображение HEIF"),
        ("doc.text", "Список снаряжения.pdf", "12 нояб. 2026, 12:31", "412 КБ", "Документ PDF"),
        ("tablecells", "waypoints-final.csv", "8 нояб. 2026, 08:02", "15 КБ", "Таблица CSV"),
        ("archivebox", "Копия — октябрь.zip", "31 окт. 2026, 22:26", "1,3 ГБ", "Архив ZIP")
    ]
    for (i, row) in files.enumerated() {
        let y = CGFloat(82 + i * 26)
        let selected = i == 2, ink: NSColor = selected ? .white : secondary
        if selected || i % 2 == 1 { box(176, y-5, 695, 26, selected ? blue : rgb(0xf4f4f6), 5) }
        icon(row.0, 198, y-1, 17, i == 0 ? .systemTeal : (selected ? .white : subtle))
        s.text(row.1, 221, y, 13, selected ? .white : .labelColor)
        s.text(row.2, 452, y, 12, ink)
        s.text(row.3, 694, y, 12, ink, align: .right)
        s.text(row.4, 720, y, 12, ink)
    }
    box(168, 324, 711, 1, rgb(0xe3e3e5))
    s.text("Выбран 1 из 8 объектов, доступно 56,3 ГБ", 523, 332, 11, secondary, align: .center)
}

try screen("menu", 454, 310, scale: 2, dark: true) { s in
    NSGradient(starting: rgb(0x596c86), ending: rgb(0x253049))!.draw(in: s.bounds, angle: 40)
    box(0, 0, 454, 26, rgb(0x273349))
    icon("apple.logo", 15, 4, 17, .white)
    box(98, 1, 45, 24, rgb(0x566278), 5)
    s.text("Quarry", 47, 5, 13.5, .white, .semibold)
    for (x, title) in [(109, "File"), (155, "Edit"), (202, "View"), (253, "Tools"), (309, "Window"), (383, "Help")] {
        s.text(title, CGFloat(x), 5, 13.5, .white)
    }
    NSGraphicsContext.saveGraphicsState()
    let shadow = NSShadow()
    shadow.shadowColor = NSColor.black.withAlphaComponent(0.35)
    shadow.shadowBlurRadius = 13
    shadow.shadowOffset = .init(width: 0, height: -5)
    shadow.set()
    box(98, 26, 269, 262, rgb(0x686b75), 13)
    NSGraphicsContext.restoreGraphicsState()
    box(98.5, 26.5, 268, 261, rgb(0x30333c), 12.5)
    let items = [
        (36, "New Document", "⌘N"), (59, "Open…", "⌘O"), (82, "Open Recent", ""),
        (116, "Close", "⌘W"), (139, "Save", "⌘S"), (162, "Duplicate", "⇧⌘S"),
        (185, "Revert To", ""), (219, "Export as PDF…", "⌥⌘E"), (253, "Print…", "⌘P")
    ]
    for y: CGFloat in [108, 211, 245] { box(111, y, 243, 0.5, rgb(0x656874)) }
    for (y, item, shortcut) in items {
        let active = item == "Export as PDF…", dimmed = item == "Save"
        if active { box(103, CGFloat(y-3), 259, 23, .systemBlue, 6) }
        s.text(item, 125, CGFloat(y), 13.5, dimmed ? rgb(0x91939a) : .white)
        if shortcut.isEmpty {
            icon("chevron.right", 340, CGFloat(y+2), 12, .white)
        } else {
            s.text(shortcut, 352, CGFloat(y), 13.5, active ? .white : rgb(dimmed ? 0x91939a : 0xc3c6ce), align: .right)
        }
    }
}

try screen("preferences", 532, 326, scale: 1) { s in
    let muted = rgb(0x696970)
    box(0, 0, 532, 326, rgb(0xf3f3f5))
    s.lights(15)
    s.text("Import Settings", 266, 12, 14, .labelColor, .semibold, align: .center)
    box(0, 41, 532, 1, rgb(0xd8d9dc))
    s.text("Save photos to", 23, 60, 13, .labelColor, .semibold)
    box(22, 83, 356, 26, rgb(0xd1d2d7), 6)
    box(23, 84, 354, 24, .white, 5)
    icon("folder.fill", 31, 87, 18, .systemTeal)
    s.text("Pictures / Winter 2026 / RAW", 56, 88)
    s.control(NSButton(title: "Choose…", target: nil, action: nil), 389, 80, 120)
    s.text("When a file already exists", 23, 131, 13, .labelColor, .semibold)
    for (i, title) in ["Keep both files", "Skip duplicates", "Replace the original"].enumerated() {
        let radio = NSButton(radioButtonWithTitle: title, target: nil, action: nil)
        radio.state = i == 0 ? .on : .off
        s.control(radio, 23, 150 + CGFloat(i * 24), 260)
    }
    s.text("A number is added to the new filename, e.g. DSC_1234-2.NEF.", 45, 233, 11, muted)
    box(23, 261, 486, 1, rgb(0xd8d9dc))
    s.control(NSButton(title: "Cancel", target: nil, action: nil), 319, 276, 90)
    s.control(NSButton(title: "Apply", target: nil, action: nil), 418, 276, 90, primary: true)
}

try screen("reader", 632, 372, scale: 2) { s in
    let ink = rgb(0x28251e), muted = rgb(0x6a665b)
    box(0, 0, 632, 372, rgb(0xfaf7ef))
    box(0, 0, 632, 42, rgb(0xedeae2))
    s.lights(15)
    icon("sidebar.left", 94, 11, 20, muted)
    s.text("Записки натуралиста", 316, 12, 13, ink, .medium, align: .center)
    icon("magnifyingglass", 550, 11, 19, muted)
    icon("bookmark", 591, 11, 19, muted)
    let heading = NSFont.systemFont(ofSize: 32, weight: .bold)
    let serif = NSFont(descriptor: heading.fontDescriptor.withDesign(.serif)!, size: 32)!
    let body = NSFont(name: "Georgia", size: 17.5)!
    s.text("Глава 4", 54, 72, 13, muted, .semibold)
    s.text("На дальнем берегу", 53, 96, 32, ink, font: serif)
    let lines = [
        "Ночью ветер стих. В шесть утра мы уже шли по льду,",
        "и под ногами хрустел тонкий слой свежего снега.",
        "За поворотом реки показалась старая переправа.",
        "От моста остались две опоры. На одной из них сидел",
        "филин и, щурясь, следил за нашей собакой."
    ]
    for (i, line) in lines.enumerated() {
        s.text(line, 54, CGFloat(153 + i * 25 + (i >= 3 ? 12 : 0)), 17.5, ink, font: body)
    }
    box(54, 313, 524, 2, rgb(0xdcd6c8), 1)
    box(54, 313, 213, 2, rgb(0x9a6f42), 1)
    s.text("Страница 72 из 177", 54, 326, 12, muted)
    s.text("До конца главы 8 мин", 578, 326, 12, muted, align: .right)
}
