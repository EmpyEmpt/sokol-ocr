import AppKit
import CoreText
import ImageIO

// Render the original challenge in a separate directory. A later OS can
// change glyph shapes, so retain the bundled PNGs for direct comparisons.
guard CommandLine.arguments.count == 2 else {
    fputs("Usage: swift tools/render_challenge.swift NEW_DIRECTORY\n", stderr)
    exit(2)
}
let output = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: false)

typealias Point = CGPoint
typealias Box = CGRect
typealias N = CGFloat
func pigment(_ value: Int, _ a: N = 1) -> CGColor {
    CGColor(srgbRed: N((value >> 16) & 255) / 255, green: N((value >> 8) & 255) / 255, blue: N(value & 255) / 255, alpha: a)
}
let white = pigment(0xffffff), ink = pigment(0x28272a)
var tsv = "image\tx\ty\twidth\theight\ttext\n"
var c: CGContext!
var width: N = 0, height: N = 0, scale: N = 0
var filename = ""
func begin(_ number: String, _ w: Int, _ h: Int, _ s: Int, _ bg: Int) {
    filename = number + ".png"
    width = N(w); height = N(h); scale = N(s)
    c = CGContext(data: nil, width: w*s, height: h*s, bitsPerComponent: 8, bytesPerRow: 0,
        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    c.translateBy(x: 0, y: height*scale); c.scaleBy(x: scale, y: -scale)
    c.setAllowsFontSmoothing(false); c.setShouldSmoothFonts(false)
    c.setShouldAntialias(true)
    c.setLineCap(.round); c.setLineJoin(.round)
    rect(0,0,width,height,pigment(bg))
}
func finish() {
    let dst = CGImageDestinationCreateWithURL(output.appendingPathComponent(filename) as CFURL, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(dst, c.makeImage()!, nil); CGImageDestinationFinalize(dst)
    c = nil
}
func path(_ x:N, _ y:N, _ w:N, _ h:N, _ r:N=0) -> CGPath {
    CGPath(roundedRect:Box(x:x,y:y,width:w,height:h),cornerWidth:r,cornerHeight:r,transform:nil)
}
func rect(_ x:N, _ y:N, _ w:N, _ h:N, _ color:CGColor, _ r:N=0) {
    c.setFillColor(color); c.addPath(path(x,y,w,h,r)); c.fillPath()
}
func edge(_ x:N, _ y:N, _ w:N, _ h:N, _ r:N, _ color:CGColor, _ size:N=1) {
    c.setStrokeColor(color); c.setLineWidth(size); c.addPath(path(x,y,w,h,r)); c.strokePath()
}
func disk(_ x:N, _ y:N, _ r:N, _ color:CGColor) {
    c.setFillColor(color); c.fillEllipse(in:Box(x:x-r,y:y-r,width:r*2,height:r*2))
}
func line(_ points: [(N,N)], _ color:CGColor, _ size:N=1) {
    c.setStrokeColor(color); c.setLineWidth(size)
    c.addLines(between:points.map { Point(x:$0.0,y:$0.1) }); c.strokePath()
}
func polygon(_ points: [(N,N)], _ color:CGColor) {
    c.setFillColor(color)
    c.addLines(between:points.map { Point(x:$0.0,y:$0.1) }); c.closePath(); c.fillPath()
}
func gradient(_ x:N, _ y:N, _ w:N, _ h:N, _ colors:[Int], _ r:N=0, _ horizontal:Bool=false) {
    c.saveGState(); c.addPath(path(x,y,w,h,r)); c.clip()
    let g = CGGradient(colorsSpace: CGColorSpace(name:CGColorSpace.sRGB), colors:colors.map{pigment($0)} as CFArray, locations:nil)!
    c.drawLinearGradient(g,start:Point(x:x,y:y),end:Point(x:horizontal ? x+w : x,y:horizontal ? y : y+h),options:[])
    c.restoreGState()
}
func shadow(_ x:N,_ y:N,_ w:N,_ h:N,_ r:N,_ color:CGColor,_ blur:N=18,_ opacity:N=0.25,_ dy:N=4) {
    c.saveGState()
    c.setShadow(offset:CGSize(width:0,height:-dy*scale),blur:blur*scale,color:pigment(0,opacity))
    rect(x,y,w,h,color,r); c.restoreGState()
}
func traffic(_ x:N, _ y:N) {
    for (i,tone) in [0xff6057,0xfdbc30,0x27c840].enumerated() {
        let u=x+N(i)*20
        disk(u,y,6.3,pigment(0,0.12)); disk(u,y,5.9,pigment(tone))
    }
}
func search(_ x:N,_ y:N, _ tint:CGColor) {
    edge(x-5,y-5,10,10,5,tint,1.7)
    line([(x+3.8,y+3.8),(x+8,y+8)],tint,1.9)
}
func chevron(_ x:N,_ y:N,_ color:CGColor, left:Bool=false) {
    let dx:N = left ? -2.6 : 2.6
    line([(x-dx,y-5),(x+dx,y),(x-dx,y+5)],color,1.7)
}
func label(_ str:String, _ x:N,_ baseline:N,_ size:N,_ color:CGColor=ink,
           _ weight:NSFont.Weight = .regular, align:N=0, mono:Bool=false,
           spans:[(String,Int)]=[], angle:N=0, halo:CGColor?=nil) {
    let font = mono ? NSFont.monospacedSystemFont(ofSize:size,weight:weight) : NSFont.systemFont(ofSize:size,weight:weight)
    let attr = NSMutableAttributedString(string:str, attributes:[.font:font,.foregroundColor:NSColor(cgColor:color)!])
    var start=0
    for (part,tone) in spans {
        let whereFound = (str as NSString).range(of:part, options:[], range:NSRange(location:start,length:attr.length-start))
        attr.addAttribute(.foregroundColor,value:NSColor(cgColor:pigment(tone))!,range:whereFound)
        start = whereFound.location + whereFound.length
    }
    let row = CTLineCreateWithAttributedString(attr)
    let width = N(CTLineGetTypographicBounds(row,nil,nil,nil))
    let origin = -(align * width * scale).rounded() / scale
    let a = CGAffineTransform(translationX:x,y:baseline).rotated(by:angle).translatedBy(x:origin,y:0).scaledBy(x:1,y:-1)
    let b = CTLineGetBoundsWithOptions(row, [.useGlyphPathBounds]).applying(a).applying(CGAffineTransform(scaleX:scale,y:scale)).integral
    tsv += "\(filename)\t\(Int(b.minX))\t\(Int(b.minY))\t\(Int(b.width))\t\(Int(b.height))\t\(str)\n"
    c.saveGState(); c.concatenate(a); c.textMatrix = .identity
    if let halo {
        c.setLineWidth(2.5); c.setStrokeColor(halo); c.setTextDrawingMode(.stroke)
        let outline = NSAttributedString(string:str, attributes:[.font:font,.foregroundColor:NSColor(cgColor:halo)!])
        c.textPosition = .zero; CTLineDraw(CTLineCreateWithAttributedString(outline),c)
    }
    c.setTextDrawingMode(.fill); c.textPosition = .zero; CTLineDraw(row,c)
    c.restoreGState()
}
struct Noise {
    var state: UInt64 = 1234567
    mutating func get() -> N {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return N(state >> 32) / N(UInt32.max)
    }
}
func sheetA() {
    begin("01", 764, 347, 1, 0x4e77b7)
    gradient(0,0,width,height,[0x417cb3,0x6792c5,0xcf95c6])
    c.saveGState()
    c.translateBy(x:175,y:0); c.rotate(by:-0.33)
    for i in 0..<90 {
        let v = N(i)
        rect(v*3,-100,260+v,580,pigment(0xd0ffff,0.013),122)
        rect(355+v*2,-150,460,600,pigment(0x704695,0.016),175)
    }
    c.restoreGState()
    shadow(14,56,728,332,11,white)
    c.saveGState(); c.addPath(path(14,56,728,332,11)); c.clip()
    rect(14,56,260,332,pigment(0xe4e9f2))
    rect(274,56,468,49,pigment(0xf8f8f8)); rect(274,105,468,1,pigment(0xdedede))
    traffic(33,81)
    let blue = pigment(0x217fea)
    rect(24,128,203,28,pigment(0xc8d3e6),6)
    for i in 0..<4 {
        let y=142+N(i)*34
        edge(36,y-5,17,11,2,blue,1.3)
        line([(36,y-4),(36,y-7),(42,y-7),(44,y-5)],blue,1.3)
    }
    label("Материалы",415,86,14,ink,.semibold)
    for i in 0...3 {
        rect(562+N(i%2)*8,73+N(i/2)*8,6,6,pigment(0x727274),1.6)
    }
    line([(590,79),(593,82),(596,79)],pigment(0x67676a),1.4)
    edge(625,76,15,12,2,pigment(0x727274),1.35)
    rect(629,74,7,5,pigment(0xf8f8f8))
    line([(632.5,81),(632.5,69)],pigment(0x727274),1.35)
    line([(629,72.5),(632.5,69),(636,72.5)],pigment(0x727274),1.35)
    search(702,79,pigment(0x727274))
    for (i,str) in ["Иллюстрации","Эскизы 03"].enumerated() {
        let x:N = 426+N(i)*193
        if i==0 {rect(x-58,134,116,100,pigment(0xe8e8e8),7)}
        rect(x-45,149,40,22,pigment(0x3eaae6),4)
        rect(x-45,155,90,64,pigment(0x3eaae6),4)
        rect(x-42,158,84,54,white,3)
        shadow(x-46,161,92,59,5,pigment(0x50bbfa),3,0.13,1)
        gradient(x-46,161,92,59,[0x98e1ff,0x72cef6,0x51b9f4],5)
        edge(x-46,161,92,59,5,pigment(0x4baddc,0.6),0.7)
        if i==0 {rect(x-54,237,108,20,pigment(0x0979ff),5)}
        label(str,x,252,13,i==0 ? white : ink,.medium,align:0.5)
    }
    c.restoreGState()
    rect(0,0,width,26,pigment(0xd5e9fe,0.85)); rect(0,25,width,1,pigment(0,0.07))
    rect(78,1,55,24,pigment(0x51677b,0.28),5)
    label("Архив",13,18,14,ink,.bold)
    label("Файл",89,18,14)
    label("Правка",144,18,14)
    label("Вид",216,18,14)
    label("Окно",264,18,14)
    label("Справка",322,18,14)
    edge(588,8,22,10,3,pigment(0x343a43,0.65))
    rect(590,10,14,6,ink,1.5); rect(612,11,1.5,4,ink,1)
    disk(638,18,1.6,ink)
    for r:N in [5,9,13] {
        c.setStrokeColor(ink); c.setLineWidth(2.1)
        c.addArc(center:Point(x:638,y:19),radius:r,startAngle:-2.3,endAngle:-0.84,clockwise:false); c.strokePath()
    }
    label("Ср, 14:36",749,18,14,ink,.medium,align:1)
    search(665,12,ink)
    shadow(78,26,252,193,7,pigment(0xf2f4f8,0.97),17,0.27,5)
    edge(78,26,252,193,7,pigment(0x26354a,0.19),0.8)
    let actions:[(String,String,N)] = [
        ("Новая папка","⇧⌘N",48),("Открыть","⌘O",74),
        ("Переименовать","",109),("Дублировать","⌘D",135),
        ("Быстрые действия","",161),("Свойства","⌘I",198)]
    rect(88,86,232,1,pigment(0xd1d4d8))
    rect(88,174,232,1,pigment(0xd1d4d8))
    rect(83,92,242,25,pigment(0x147bf6),5)
    for (name,key,y) in actions {
        label(name,99,y,14,y==109 ? white : ink)
        if !key.isEmpty { label(key,313,y,14,pigment(0x65686c),align:1) }
    }
    chevron(310,156,ink)
    finish()
}
func sheetB() {
    begin("02",716,366,2,0x1d212d)
    let muted = pigment(0x9ca8c3), pale = pigment(0xe3e8f4), bar = pigment(0x282e3d)
    rect(0,0,width,47,bar); rect(0,47,width,1,pigment(0x11151e))
    traffic(20,23)
    edge(95,15,20,16,3,muted,1.4); line([(102,15),(102,31)],muted,1.4)
    chevron(146,23,muted,left:true); chevron(176,23,pigment(0x64718c))
    polygon([(288,15),(298,15),(302,19),(302,32),(288,32)],pigment(0x729fee))
    polygon([(298,15),(298,19),(302,19)],pigment(0xcbd6f0))
    label("ChartView.swift",310,28,13,pale,.semibold)
    search(636,22,muted)
    line([(668,16),(680,23),(668,30),(668,16)],muted,1.6)
    rect(55,48,0.5,286,pigment(0x323949))
    rect(55,194,658,26,pigment(0x2a3244))
    rect(709,55,5,111,pigment(0x596275),3)
    let kw = 0xeb9fea, val=0xf5c38b, method=0x94c5ff, identifier=0xb6dfde
    let entries:[(String, [(String,Int)])] = [
        ("let bins = [3, 5, 8, 13]", [("let",kw),("bins",identifier),("3",val),("5",val),("8",val),("13",val)]),
        ("let peak = bins.max() ?? 1",[("let",kw),("peak",identifier),("bins",identifier),("max",method),("1",val)]),
        ("",[]),
        ("// Ширина столбца в точках",[]),
        ("let step = max(width / 4, 6)",[("let",kw),("step",identifier),("max",method),("width",identifier),("4",val),("6",val)]),
        ("let offset = (step - 2) / 2",[("let",kw),("offset",identifier),("step",identifier),("2",val),("2",val)]),
        ("",[]),
        ("drawBars(bins, peak: peak, step: step, inset: offset)", [("drawBars",method),("bins",identifier),("peak: ",0xc7b7f9),("peak",identifier),("step: ",0xc7b7f9),("step",identifier),("inset: ",0xc7b7f9),("offset",identifier)])
    ]
    for (i,entry) in entries.enumerated() {
        let y = N(i)*26+82
        label(String(i+34),40,y,12,i==5 ? pale : pigment(0x8491a8),align:1,mono:true)
        if !entry.0.isEmpty {
            label(entry.0,73,y,15,i==3 ? pigment(0x96af9e) : pale,mono:true,spans:entry.1)
        }
    }
    rect(0,334,width,32,bar)
    for (x,y) in [(20,344),(20,355),(29,344)] { edge(N(x)-2,N(y)-2,4,4,2,muted,1.2) }
    line([(20,346),(20,353)],muted,1.2); line([(29,346),(29,349),(20,351)],muted,1.2)
    label("feature/bars",38,354,12,muted,.medium)
    label("Line 39, Col 28",451,354,12,muted)
    label("UTF-8",571,354,12,muted)
    label("Swift",643,354,12,muted)
    finish()
}
func dusk() {
    c.saveGState(); c.translateBy(x:15,y:68); c.clip(to:Box(x:0,y:0,width:585,height:390))
    var rng = Noise(state:43814)
    gradient(0,0,585,249,[0x485982,0xa18ca9,0xedaaa0,0xffcb96,0xffe6b4])
    for n in 0..<1200 {
        let start = rng.get()*615-60
        let band = rng.get()*3
        let y = 56+round(band)*31+sin(0.013*start+round(band))*8+rng.get()*15
        let len = rng.get()*64
        line([(start,y),(start+len,y-len/16)],pigment(n%3 == 0 ? 0x844b6a : 0xffc299,rng.get()*0.085),0.4+rng.get()*2.2)
    }
    for i in 0..<70 { disk(368,162,20+N(i)*1.44,pigment(0xffcc66,0.008)) }
    disk(368,162,22,pigment(0xffefd7))
    let hills: [(Int,[N])] = [
        (0xd49189,[133,170,155,162,122,158,143,156,150,178,202,193,201,158,184,143,152,138,150,141,142]),
        (0xad7082,[105,124,145,124,166,182,155,169,182,194,214,220,215,201,195,180,144,157,127,99,110]),
        (0x795b77,[195,168,174,166,173,184,192,198,219,211,219,224,225,222,215,194,175,177,154,166,159]),
        (0x534560,[143,172,174,198,203,205,216,226,228,228,238,238,238,230,224,217,207,197,193,174,163]),
        (0x2d304b,[182,199,210,212,214,222,230,236,237,240,240,240,240,237,235,230,219,199,209,204,186])
    ]
    gradient(0,239,585,151,[0xe7a99a,0xa17e8e,0x444760])
    for (j,hill) in hills.enumerated() {
        let (tone,h) = hill
        var pts:[(N,N)] = []
        var rag:N = 0
        for i in 0...1170 {
            let x = N(i)/2
            let step = x/29.25
            let idx = min(Int(step),h.count-2)
            let dy = h[idx+1] - h[idx]
            rag = 0.94*rag+(rng.get()-0.5)*2.1
            let y = h[idx]+(step-N(idx))*dy+rag
            pts.append((x,y))
            if j>2 && y<233 {
                let b = rng.get()*N(j)*2.5
                polygon([(x-2,y+2),(x,y-b),(x+2,y+2)],pigment(tone))
            }
        }
        polygon(pts+[(585,240),(0,240)],pigment(tone))
        let reflected=pts.map{p in (p.0,480-p.1+rng.get()*2)}
        polygon(reflected+[(585,239),(0,239)],pigment(tone,0.63))
    }
    for i in 0..<6900 {
        let x=rng.get()*604-22, y=240+rng.get()*156
        let len=0.5+rng.get()*13
        let warm = abs(x-364)<rng.get()*(16+(y-240)*0.45)
        let tint = warm ? 0xffdb9c : i%2==0 ? 0xf1baaa : 0x393e58
        line([(x,y),(x+len,y)],pigment(tint,rng.get()*(warm ? 0.65 : 0.18)),0.23+rng.get()*0.82)
    }
    let low = pigment(0x171d34)
    for i in 0..<170 {
        let x = i<116 ? rng.get()*165-18 : 506+rng.get()*100
        let h = i<116 ? (165-x)*(0.42+rng.get()*0.88) : (x-498)*(0.38+rng.get()*0.86)
        let y:N = 406-h
        polygon([(x,y-1),(x-3,418),(x+3,418)],low)
        for t in 0..<65 {
            let v=N(t)/65
            let branch = (t%2==0 ? 1 : -1)*(v*h*0.14)*(0.32+0.79*rng.get())
            let yy = y+v*h
            polygon([(x,yy-3),(x+branch,yy+abs(branch)*0.55),(x,yy+2.3+abs(branch)*0.45)],low)
        }
    }
    for i in 0..<45000 {
        rect(rng.get()*585,rng.get()*390,0.5,0.5,pigment(i%2==0 ? 0xffffff : 0x160b18,0.05))
    }
    c.restoreGState()
}
func sheetC() {
    begin("03",876,495,2,0x18181a)
    let fog = pigment(0xaaaab0), snow=pigment(0xeeeef1), panel=pigment(0x2a2a2d)
    rect(0,0,width,51,panel); rect(615,51,width-615,444,panel)
    traffic(21,25)
    rect(97,11,146,28,pigment(0x1d1c1e),7)
    rect(172,12,70,26,pigment(0x535356),6)
    label("Library",135,30,12,fog,.medium,align:0.5)
    label("Edit",207,30,12,snow,.medium,align:0.5)
    label("Плато в сумерках",443,31,14,snow,.semibold,align:0.5)
    rect(778,12,81,27,pigment(0x414145),6)
    label("Export…",818,30,12,snow,.medium,align:0.5)
    dusk()
    rect(29,420,155,25,pigment(0x141321,0.64),5)
    label("f/4.0 · 1/125 s · ISO 200",40,437,12,snow,.medium)
    edge(241,470,11,11,5.5,fog,1.2)
    line([(251,480),(255,484)],fog,1.6);line([(244,475.5),(249,475.5)],fog)
    label("32%",308,480,12,fog,.medium,align:0.5)
    edge(362,470,11,11,5.5,fog,1.2)
    line([(372,480),(376,484)],fog,1.6);line([(365,475.5),(370,475.5)],fog);line([(367.5,473),(367.5,478)],fog)
    rect(634,67,223,77,pigment(0x18181a),4)
    for n in 1...3 { rect(634+N(n)*56,68,0.5,75,pigment(0x37373b)) }
    var rng = Noise(state:4567)
    c.saveGState(); c.setBlendMode(.screen)
    for (i,tone) in [0xf46563,0x55bd87,0x638ced].enumerated() {
        var series:[(N,N)] = [(635,143)]
        for t in 0...220 {
            let x = N(t), j=N(i)
            let a = (x-48+j*8)/23, b = (x-128-j*10)/35, d = (x-189-j*5)/8
            let m = (31+j*4)*exp(-a*a)+27*exp(-b*b)+40*exp(-d*d)
            series.append((635+x,143-m*(0.6+rng.get()*0.77)))
        }
        polygon(series+[(855,143)],pigment(tone,0.69))
    }
    c.restoreGState()
    for (y,txt) in [(176,"Light"),(379,"Color")] {
        let by=N(y)
        line([(636,by-7),(640,by-3),(644,by-7)],fog,1.4)
        label(txt,653,by,13,snow,.semibold)
        for j in 0..<3 {disk(842+N(j)*5,by-5,1.15,fog)}
    }
    let sliders:[(N,String,String,N)] = [(204,"Exposure","−0.35",0.40),(246,"Contrast","+12",0.60),(288,"Highlights","−28",0.26),(330,"Shadows","+24",0.73),(407,"Temperature","5650 K",0.56),(449,"Vibrance","+8",0.58)]
    for (y,txt,value,fraction) in sliders {
        label(txt,636,y,12,pigment(0xd8d8dd))
        rect(802,y-14,55,19,pigment(0x1c1c1f),4)
        label(value,851,y,11.5,pigment(0xf4f4f7),.medium,align:1)
        if y==407 {
            gradient(636,y+12,220,3,[0x6a9cfb,0xcacacc,0xffbe56],1.5,true)
        } else {
            rect(636,y+12,220,3,pigment(0x505054),1.5)
            let x=636+220*fraction
            rect(min(746,x),y+12,abs(746-x),3,pigment(0xbcbcc2),1.5)
        }
        disk(636+220*fraction,y+13.5,5.6,pigment(0x17171a)); disk(636+220*fraction,y+13.5,4.7,snow)
    }
    rect(633,359,225,0.5,pigment(0x555559))
    finish()
}
func sheetD() {
    begin("04", 720, 425, 1, 0xfdfdfd)
    let grey = pigment(0x64666e), axis = pigment(0x6a6b75), green=pigment(0x16775d)
    gradient(0,0,width,51,[0xf8f8f8,0xf0f0f0]); rect(0,50,width,1,pigment(0xdedede))
    traffic(22,25)
    edge(94,18,18,15,3,grey,1.4); line([(100,18),(100,33)],grey,1.4)
    label("Энергия",135,30,15,ink,.bold)
    chevron(507,25,grey,left:true)
    label("16 июня 2026 г.",589,30,13,ink,.medium,align:0.5)
    chevron(672,25,grey)
    label("Потребление",34,96,23,ink,.bold)
    rect(459,73,230,27,pigment(0xeaeaec),7)
    shadow(460,74,73,25,6,white,3,0.18,1)
    rect(611,79,1,15,pigment(0xd0d0d3))
    label("День",496,91,12,ink,.medium,align:0.5)
    label("Неделя",572,91,12,ink,.regular,align:0.5)
    label("Месяц",650,91,12,ink,.regular,align:0.5)
    label("18,6 кВт·ч",34,134,21,green,.semibold)
    label("−7% за сутки",166,133,12,grey,.medium)
    for (i,str) in ["2,0","1,5","1,0","0,5","0"].enumerated() {
        let y=176+N(i)*43
        label(str,57,y+4,11,axis,.regular,align:1)
        rect(70,y,613,1,pigment(i==4 ? 0xc5c8ca : 0xe9eaeb))
    }
    for (i,str) in ["00:00","06:00","12:00","18:00","24:00"].enumerated() {
        let x=70+153*N(i)
        label(str,x,370,11,axis,.regular,align:0.5)
        c.saveGState(); c.setLineDash(phase:0,lengths:[2,4])
        line([(x,176),(x,348)],pigment(0xe1e3e5))
        c.restoreGState()
    }
    let bars:[N] = [0.35,0.22,0.16,0.14,0.19,0.36,0.78,1.52,1.28,0.65,0.5,0.63,1.24,0.86,0.69,0.65,0.7,1.23,1.6,1.77,1.33,0.91,0.51,0.33]
    for (i,val) in bars.enumerated() {
        let x=74+N(i)*25.5, h=val*86
        rect(x,348-h,17,h,pigment(i==19 ? 0x126e58 : 0x65b79e),3)
        rect(x,345,17,3,pigment(i==19 ? 0x126e58 : 0x65b79e))
    }
    let tip:N=567
    shadow(tip-51,148,102,34,7,pigment(0x282e33),9,0.19,1)
    polygon([(tip-6,181),(tip,187),(tip+6,181)],pigment(0x282e33))
    label("1,77 кВт·ч",tip,170,13,white,.semibold,align:0.5)
    disk(39,402,4,pigment(0x65b79e))
    label("Все устройства",50,406,12,grey)
    finish()
}
func sheetE() {
    begin("05", 854, 493, 1, 0xebeae6)
    let road = white, water = pigment(0xa6d7ef), park = pigment(0xbde5b7)
    let lettering = pigment(0x596273), flora=pigment(0x2d764b), sea = pigment(0x2c74a3)
    let blue = pigment(0x0576ef), border = pigment(0xdad7d0), halo = pigment(0xffffff,0.93)
    var rng = Noise(state:34774)
    c.saveGState(); c.rotate(by:-0.165)
    for row in 0..<12 {
        for col in -1..<10 {
            let x=N(col)*102, y=N(row)*67
            if (col+row*3)%11==0 {
                rect(x+3,y+3,96,61,park,3)
            } else {
                for j in 0..<7 {
                    let u=x+9+N(j%4)*22, v=y+9+N(j/4)*24
                    let w=12+9*rng.get(), h=10+12*rng.get()
                    rect(u,v,w,h,pigment(j%3==0 ? 0xdfdad4 : 0xe2dfda),1)
                    edge(u,v,w,h,1,pigment(0xd7d3cb),0.4)
                }
            }
        }
        line([(-130,67*N(row)),(990,67*N(row))],road,7)
    }
    for i in -1...9 {line([(102*N(i),0),(102*N(i),762)],road,7)}
    rect(309,70,198,128,park,3)
    line([(336,117),(369,139),(430,83),(468,100),(478,166),(445,181),(403,145),(378,165),(341,163),(336,117)],pigment(0xe4f3d9),3.8)
    line([(307,173),(372,135),(423,146),(472,128),(503,132)],pigment(0xe4f3d9),3)
    for i in 0..<98 {
        disk(315+rng.get()*184,76+rng.get()*116,2+rng.get()*6,pigment(i%3==0 ? 0x78b876 : 0x92d080,0.26))
    }
    for y:N in [201,402] {
        line([(-130,y),(920,y)],border,19); line([(-130,y),(920,y)],road,17)
    }
    c.restoreGState()
    let river:[(N,N)] = [(555,-80),(603,28),(612,124),(577,231),(610,349),(670,441),(667,558)]
    line(river,park,111); line(river,water,94)
    let overpass:[(N,N)] = [(-50,212),(440,131),(711,86),(894,55)]
    line(overpass,border,18); line(overpass,road,15.5)
    let crossing:[(N,N)] = [(465,330),(737,285),(925,253)]
    line(crossing,border,21); line(crossing,road,18)
    line([(655,354),(636,359),(638,369),(656,363)],pigment(0xfaf5e9),8)
    for (x,y) in [(723,216),(340,295),(779,411),(261,69),(409,411)] {
        let u=N(x), v=N(y)
        disk(u,v,8,white); disk(u,v,6.6,pigment(0x9477be))
        rect(u-2.8,v-1.6,5.6,4.4,white,0.6)
        polygon([(u-3.6,v-1.7),(u,v-4),(u+3.6,v-1.7)],white)
    }
    let route:[(N,N)] = [(420,109),(434,132),(437,154),(453,248),(556,231),(568,315),(682,296),(691,350),(655,356)]
    line(route,white,10); line(route,blue,6)
    for i in [1,3,4,5,6,7] {
        disk(route[i].0,route[i].1,3.8,blue); disk(route[i].0,route[i].1,1.9,white)
    }
    disk(420,109,9,white); disk(420,109,7,blue); disk(420,109,3.5,white)
    polygon([(645,344),(655,357),(665,344)],pigment(0xe44842))
    disk(655,338,11.5,pigment(0xe44842)); disk(655,338,4.4,white)
    label("Cedar Park",404,77,14,flora,.semibold,align:0.5,halo:pigment(0xe5f2d8))
    label("Pier District",730,169,17,lettering,.bold,align:0.5,halo:halo)
    label("Willow St",279,162,11,lettering,.medium,angle:-0.165,halo:halo)
    label("New Quay Rd",688,93,11,lettering,.medium,angle:-0.165,halo:halo)
    label("Mill Lane",281,367,11,lettering,.medium,angle:-0.165,halo:halo)
    label("River Lea",598,234,12,sea,.medium,angle:-1.26,halo:water)
    label("Art House",737,221,12,pigment(0x75518b),.semibold,halo:halo)
    label("City Hall",354,300,12,pigment(0x75518b),.semibold,halo:halo)
    label("Lantern Pier",710,354,13,pigment(0xac3930),.semibold,halo:halo)
    label("Rail Museum",423,416,12,pigment(0x75518b),.semibold,halo:halo)
    label("Orchard",97,394,16,lettering,.semibold,halo:halo)
    shadow(16,16,236,262,12,pigment(0xfdfdfd,0.98),15,0.19,3)
    edge(16,16,236,262,12,pigment(0x313344,0.16),0.7)
    traffic(36,37)
    label("Directions",145,42,14,ink,.bold,align:0.5)
    rect(29,60,208,75,pigment(0xebebef),8)
    disk(44,79,5.6,blue); disk(44,79,2.4,white)
    for y in [90,96,102] { disk(44,N(y),1.2,lettering) }
    disk(44,114,5.6,pigment(0xe44842));disk(44,114,2.4,white)
    rect(59,97,163,1,pigment(0xd2d3d9))
    label("Cedar Park",61,84,13,ink,.medium)
    label("Lantern Pier",61,120,13,ink,.medium)
    label("Walk",31,165,14,lettering,.medium)
    label("14 min",235,166,19,ink,.semibold,align:1)
    label("1.1 km · Mostly flat",31,190,13,lettering)
    rect(30,209,207,33,blue,8)
    label("Start",133,231,14,white,.semibold,align:0.5)
    label("Leave now",133,264,12,blue,.medium,align:0.5)
    shadow(798,16,40,40,9,white,6,0.18,2)
    polygon([(807,37),(828,26),(818,47),(816,38)],blue)
    shadow(798,398,40,78,9,white,6,0.18,2)
    line([(811,417),(825,417)],lettering,1.6);line([(818,410),(818,424)],lettering,1.6)
    rect(804,437,28,1,border);line([(811,457),(825,457)],lettering,1.6)
    line([(21,466),(21,471),(107,471),(107,466)],white,5)
    line([(21,466),(21,471),(107,471),(107,466)],lettering,2)
    label("100 m",64,463,11,lettering,.semibold,align:0.5,halo:halo)
    finish()
}
sheetA()
sheetB()
sheetC()
sheetD()
sheetE()
try tsv.write(to:output.appendingPathComponent("reference.tsv"),atomically:true,encoding:.utf8)
