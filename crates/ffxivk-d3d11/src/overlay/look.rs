//! What the display and the panel look like: letters and curves on a dark backing, close to MangoHud. No borders, pictures or
//! animations.
//!
//! All lengths are for a window that is 1080 pixels high, and grow with it.

use super::numbers::{FRAMES, GPU, Numbers, SAMPLES};
use crate::choices::{Choices, Corner, Size};
use epaint::{
    Color32, FontFamily, FontId, Mesh, Pos2, Rect, Shape, Stroke, TessellationOptions, Tessellator,
    emath::{pos2, vec2},
    text::{FontData, FontDefinitions, Fonts, TextOptions, ViewportKey},
};
use ffxivk_gpu::triangles::Corner as Vertex;
use std::sync::Arc;

/// How high the window is that all lengths are for.
const HEIGHT: f32 = 1080.0;
/// From the edge of the window.
const EDGE: f32 = 12.0;
const WIDTH: f32 = 300.0;
const LINE_WIDTH: f32 = 350.0;
/// Between the backing's edge and what is on it.
const PADDING: f32 = 10.0;
const INNER: f32 = WIDTH - 2.0 * PADDING;
/// Between the display and the panel.
const GAP: f32 = 2.0;

const WHITE: Color32 = Color32::WHITE;
const GREY: Color32 = Color32::from_rgb(0xD8, 0xD8, 0xD8);
/// Of the three curves with the same scale, and of the letters next to them.
const CPU: Tint = Tint {
    text: Color32::from_rgb(0x7C, 0xC6, 0xFA),
    line: Color32::from_rgb(0x6D, 0xBD, 0xF5),
    fill: Color32::from_rgb(0x3B, 0x97, 0xD9),
};
const GRAPHICS: Tint = Tint {
    text: Color32::from_rgb(0x6C, 0xE3, 0xA4),
    line: Color32::from_rgb(0x5F, 0xDB, 0x9B),
    fill: Color32::from_rgb(0x35, 0xA5, 0x6E),
};
const MEMORY: Tint = Tint {
    text: Color32::from_rgb(0xE0, 0xA6, 0xF0),
    line: Color32::from_rgb(0xE0, 0xA6, 0xF0),
    fill: Color32::from_rgb(0xB5, 0x72, 0xC9),
};
const LONG_FRAME: Color32 = Color32::from_rgb(0xFF, 0xB0, 0x2E);
const ON: Color32 = Color32::from_rgb(0x6B, 0xE6, 0x8A);
const OFF: Color32 = Color32::from_rgb(0xD0, 0xD0, 0xD0);
const CANNOT: Color32 = Color32::from_rgb(0xB8, 0xB8, 0xB8);
const HINT: Color32 = Color32::from_rgb(0xCF, 0xCF, 0xCF);

/// The top of the curve with the time of each frame, in milliseconds, and of the one in the single line.
const FRAME_TOP: f32 = 30.0;
const LINE_TOP: f32 = 33.0;
/// The same for the three small curves. They have to have the same one, so that the highest is what the others wait for.
const PART_TOP: f32 = 25.0;
/// A frame is long if it takes this much longer than the average.
const LONG: f32 = 1.35;
/// One of the three holds the frame up if it takes this much longer than the next one.
const CLEARLY: f32 = 1.1;

#[derive(Clone, Copy)]
struct Tint {
    text: Color32,
    line: Color32,
    fill: Color32,
}

/// A line of the panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Row {
    Upscaler,
    Preset,
    Generation,
    AntiLag,
    Pacing,
    Engine,
    Reshade,
    Size,
    Corner,
    Background,
    /// The last line, which names the key.
    Key,
}

impl Row {
    const fn label(self) -> &'static str {
        match self {
            Self::Upscaler => "Upscaler",
            Self::Preset => "Preset",
            Self::Generation => "Frame generation",
            Self::AntiLag => "Anti-Lag",
            Self::Pacing => "Even frames",
            Self::Engine => "Faster engine",
            Self::Reshade => "ReShade",
            Self::Size => "Display",
            Self::Corner => "Corner",
            Self::Background => "Background",
            Self::Key => "",
        }
    }
}

/// What a line of the panel says at its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Switch(bool),
    /// Why it does nothing now.
    Cannot(&'static str),
    Choice(&'static str),
}

/// The panel, if it is open.
pub struct Panel {
    pub switches: Vec<(Row, State)>,
    pub choices: [(Row, State); 3],
    pub hint: String,
    /// Where the pointer is, in pixels of the window, and whether we have to draw it.
    pub pointer: Option<[f32; 2]>,
    pub draws_pointer: bool,
}

/// Everything that there is to see.
pub struct Sight<'a> {
    pub choices: Choices,
    pub numbers: &'a Numbers,
    pub curve: &'a [f32],
    pub curves: &'a [Vec<f32>; 3],
    /// Whether there are frames in between now, so that more are shown than the game draws.
    pub shows_more: bool,
    pub panel: Option<&'a Panel>,
}

/// What to draw, and where one can click. All in pixels of the window.
#[derive(Default)]
pub struct Painting {
    pub corners: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// All of it.
    pub areas: Vec<Rect>,
    pub rows: Vec<(Rect, Row)>,
}

pub struct Painter {
    fonts: Fonts,
}

fn family(name: &str) -> FontFamily {
    FontFamily::Name(name.into())
}

const USUAL: &str = "usual";
const BOLD: &str = "bold";

const TEXT: TextOptions = TextOptions {
    max_texture_side: 2048,
    color_transfer_function: epaint::FontColorTransferFunction::DARK_MODE_DEFAULT,
    font_hinting: true,
    subpixel_binning: true,
};

/// Where a text is, seen from its place.
#[derive(Clone, Copy)]
enum Side {
    Left,
    Right,
}

/// How a text looks.
#[derive(Clone, Copy)]
struct Style {
    size: f32,
    is_bold: bool,
    color: Color32,
}

const fn usual(size: f32, color: Color32) -> Style {
    Style {
        size,
        is_bold: false,
        color,
    }
}

const fn bold(size: f32, color: Color32) -> Style {
    Style {
        size,
        is_bold: true,
        color,
    }
}

impl Painter {
    pub fn new() -> Self {
        let mut definitions = FontDefinitions::empty();
        for (name, font) in [
            (
                USUAL,
                include_bytes!("../../fonts/JetBrainsMono-SemiBold.ttf").as_slice(),
            ),
            (
                BOLD,
                include_bytes!("../../fonts/JetBrainsMono-Bold.ttf").as_slice(),
            ),
        ] {
            let data = Arc::new(FontData::from_static(font));
            definitions.font_data.insert(name.into(), data);
            definitions.families.insert(family(name), vec![name.into()]);
        }
        Self {
            fonts: Fonts::new(TEXT, definitions),
        }
    }

    /// Whether there are new letters since the last time. It could say which part is new, but they come rarely, so all of the
    /// texture is made anew then.
    pub fn has_new_letters(&mut self) -> bool {
        self.fonts.font_image_delta().is_some()
    }

    /// The texture with the letters: its size, and four bytes for each texel.
    pub fn letters(&self) -> ([usize; 2], Vec<u8>) {
        let image = self.fonts.image();
        let bytes = image.pixels().iter().flat_map(|color| color.to_array());
        (image.resolution(), bytes.collect())
    }

    /// Draws everything for a window of this size.
    pub fn paint(&mut self, [width, height]: [f32; 2], sight: &Sight<'_>) -> Painting {
        let scale = height / HEIGHT;
        self.fonts.begin_pass(TEXT, ViewportKey::default());
        let mut canvas = Canvas {
            fonts: &mut self.fonts,
            scale,
            shapes: Vec::new(),
            backing: Color32::from_black_alpha(
                (f32::from(sight.choices.background.0) * 2.55).round() as u8,
            ),
        };
        let mut painting = Painting::default();
        let display = match sight.choices.size {
            Size::Full => Some([WIDTH, 214.0]),
            Size::Small => Some([WIDTH, 116.0]),
            Size::Line => Some([LINE_WIDTH, 30.0]),
            Size::Off => None,
        };
        let panel = sight.panel.map(|panel| [WIDTH, panel_height(panel)]);
        let boxes = [display, panel];
        let all = boxes.iter().flatten();
        let whole = vec2(
            all.clone().map(|[width, _]| *width).fold(0.0, f32::max),
            all.map(|[_, height]| *height).sum::<f32>()
                + if display.is_some() && panel.is_some() {
                    GAP
                } else {
                    0.0
                },
        );
        let window = vec2(width, height) / scale;
        let (is_right, is_low) = match sight.choices.corner {
            Corner::TopLeft => (false, false),
            Corner::TopRight => (true, false),
            Corner::BottomRight => (true, true),
            Corner::BottomLeft => (false, true),
        };
        let left = |width: f32| {
            if is_right {
                window.x - EDGE - width
            } else {
                EDGE
            }
        };
        let mut top = if is_low {
            window.y - EDGE - whole.y
        } else {
            EDGE
        };
        if let Some([width, height]) = display {
            let place = Rect::from_min_size(pos2(left(width), top), vec2(width, height));
            canvas.back(place);
            match sight.choices.size {
                Size::Full => canvas.full(place.min, sight),
                Size::Small => canvas.small(place.min, sight),
                _ => canvas.line(place.min, sight),
            }
            painting.areas.push(place * scale);
            top = place.max.y + GAP;
        }
        if let (Some([width, height]), Some(panel)) = (panel, sight.panel) {
            let place = Rect::from_min_size(pos2(left(width), top), vec2(width, height));
            canvas.back(place);
            painting.rows = canvas.panel(place.min, panel);
            painting.areas.push(place * scale);
            if let Some([x, y]) = panel.pointer.filter(|_| panel.draws_pointer) {
                canvas.pointer(pos2(x, y) / scale);
            }
        }
        let shapes = canvas.shapes;
        for (place, _) in &mut painting.rows {
            *place = *place * scale;
        }
        self.finish(shapes, scale, [width, height], &mut painting);
        painting
    }

    /// Makes triangles of everything.
    fn finish(
        &self,
        shapes: Vec<Shape>,
        scale: f32,
        [width, height]: [f32; 2],
        painting: &mut Painting,
    ) {
        let options = TessellationOptions {
            prerasterized_discs: false,
            ..TessellationOptions::default()
        };
        let atlas = self.fonts.font_image_resolution();
        let mut tessellator = Tessellator::new(scale, options, atlas, Vec::new());
        let mut mesh = Mesh::default();
        for shape in shapes {
            tessellator.tessellate_shape(shape, &mut mesh);
        }
        let texels = atlas.map(|length| length as f32);
        let corner = |vertex: &epaint::Vertex| {
            let place = vertex.pos * scale;
            Vertex {
                place: [place.x / width * 2.0 - 1.0, place.y / height * 2.0 - 1.0],
                texel: [vertex.uv.x * texels[0], vertex.uv.y * texels[1]],
                color: vertex.color.to_array(),
            }
        };
        painting.corners = mesh.vertices.iter().map(corner).collect();
        painting.indices = mesh.indices;
    }
}

/// Of the panel's lines.
const ROW: f32 = 27.0;
/// Where the two arrows of a choice stand, from the left end of its line. They stay there, whatever is between them.
/// There is room for twelve letters, and for the longest label before them.
const ARROWS: [f32; 2] = [WIDTH - PADDING - 128.0, WIDTH - PADDING - 4.0];
/// Each of them can be clicked this far to its sides.
const REACH: f32 = 13.0;

/// The part of a line that goes back, from the arrow's left to the middle of the choice.
pub fn back_of(line: Rect) -> Rect {
    let scale = line.width() / WIDTH;
    let from = line.min.x + (ARROWS[0] - REACH) * scale;
    let to = line.min.x + (ARROWS[0] + ARROWS[1]) / 2.0 * scale;
    Rect::from_min_max(pos2(from, line.min.y), pos2(to, line.max.y))
}
const RULE: f32 = 11.0;
const HINT_ROW: f32 = 18.0;

fn panel_height(panel: &Panel) -> f32 {
    let rows = (panel.switches.len() + panel.choices.len()) as f32;
    5.0 + rows * ROW + RULE + 3.0 + HINT_ROW + 6.0
}

/// A colour that lets something through.
fn faint(color: Color32, part: f32) -> Color32 {
    color.gamma_multiply(part)
}

struct Canvas<'a> {
    fonts: &'a mut Fonts,
    scale: f32,
    shapes: Vec<Shape>,
    backing: Color32,
}

impl Canvas<'_> {
    fn back(&mut self, place: Rect) {
        self.shapes
            .push(Shape::rect_filled(place, 0.0, self.backing));
    }

    /// Writes something whose letters stand on `place`, and returns how wide it is. Each letter has a dark edge, so that one can
    /// read it in front of snow, too.
    fn text(&mut self, place: Pos2, side: Side, style: Style, text: &str) -> f32 {
        let name = if style.is_bold { BOLD } else { USUAL };
        let font = FontId::new(style.size, family(name));
        let mut view = self.fonts.with_pixels_per_point(self.scale);
        let galley = view.layout_no_wrap(text.into(), font, style.color);
        let width = galley.size().x;
        let first = galley.rows.first();
        let foot = first.map_or(0.0, |row| {
            row.pos.y + row.glyphs.first().map_or(0.0, |glyph| glyph.pos.y)
        });
        let left = match side {
            Side::Left => place.x,
            Side::Right => place.x - width,
        };
        let at = pos2(left, place.y - foot);
        let edge = Color32::from_black_alpha(0x99);
        for by in [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]] {
            let at = at + vec2(by[0], by[1]);
            let shape = Shape::galley_with_override_text_color(at, galley.clone(), edge);
            self.shapes.push(shape);
        }
        self.shapes.push(Shape::galley(at, galley, style.color));
        width
    }

    fn width(&mut self, style: Style, text: &str) -> f32 {
        let name = if style.is_bold { BOLD } else { USUAL };
        let font = FontId::new(style.size, family(name));
        let mut view = self.fonts.with_pixels_per_point(self.scale);
        view.layout_no_wrap(text.into(), font, style.color).size().x
    }

    /// Where letters of this size stand in a line of this height that begins at `top`.
    const fn foot(top: f32, height: f32, size: f32) -> f32 {
        /// How far the font goes above and below that, for a size of 1.
        const UP: f32 = 1.02;
        const DOWN: f32 = 0.3;
        top + (height - (UP + DOWN) * size) / 2.0 + UP * size
    }

    /// The first line: a number and what it is, for each of these.
    fn top(&mut self, at: Pos2, foot: f32, sizes: [f32; 3], margin: f32, sight: &Sight<'_>) -> f32 {
        let [large, number, unit] = sizes;
        let whole = |rate: f32| format!("{rate:.0}");
        let numbers = sight.numbers;
        let is_line = sight.choices.size == Size::Line;
        // Without frames in between, its place stays empty, so that nothing moves when they begin.
        let all = [
            (whole(numbers.rate), large, "FPS", true),
            (whole(numbers.low), number, "1% LOW", true),
            (whole(numbers.shown), number, "SHOWN", sight.shows_more),
        ];
        let all = &all[..if is_line { 2 } else { 3 }];
        let mut widths = Vec::new();
        for (text, size, name, _) in all {
            let text = self.width(bold(*size, WHITE), text);
            widths.push(text + margin + self.width(usual(unit, GREY), name));
        }
        let gap = if is_line {
            10.0
        } else {
            (INNER - widths.iter().sum::<f32>()) / (all.len() - 1) as f32
        };
        let mut left = at.x;
        for ((text, size, name, is_there), width) in all.iter().zip(&widths) {
            if *is_there {
                let end = self.text(pos2(left, foot), Side::Left, bold(*size, WHITE), text);
                let place = pos2(left + end + margin, foot);
                self.text(place, Side::Left, usual(unit, GREY), name);
            }
            left += width + gap;
        }
        left - gap
    }

    /// A curve with one value for each step to the right, the newest at the right end.
    fn curve(
        &mut self,
        place: Rect,
        values: &[f32],
        top: f32,
        tint: Option<Tint>,
        is_filled: bool,
    ) {
        let skipped = values.len().saturating_sub(place.width() as usize);
        let values = &values[skipped..];
        if values.len() < 2 {
            return;
        }
        let height = place.height();
        let points: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(step, value)| {
                let up = (value / top).clamp(0.0, 1.0) * (height - 2.0);
                pos2(
                    place.min.x + step as f32 + 0.5,
                    place.min.y + height - 1.0 - up,
                )
            })
            .collect();
        let is_large = tint.is_none();
        let (line, fill) = tint.map_or((WHITE, WHITE), |tint| (tint.line, tint.fill));
        if is_filled {
            let color = faint(fill, if is_large { 0.2 } else { 0.55 });
            let mut mesh = Mesh::default();
            for (step, point) in points.iter().enumerate() {
                mesh.colored_vertex(*point, color);
                mesh.colored_vertex(pos2(point.x, place.max.y), color);
                if step > 0 {
                    let last = step as u32 * 2;
                    mesh.add_triangle(last - 2, last - 1, last);
                    mesh.add_triangle(last - 1, last + 1, last);
                }
            }
            self.shapes.push(Shape::mesh(mesh));
        }
        if is_large {
            let edge = Stroke::new(3.4, Color32::from_black_alpha(0xAA));
            self.shapes.push(Shape::line(points.clone(), edge));
        }
        let width = if is_large { 1.6 } else { 1.4 };
        self.shapes
            .push(Shape::line(points.clone(), Stroke::new(width, line)));
        if is_large {
            let usual = values.iter().sum::<f32>() / values.len() as f32;
            for (step, value) in values.iter().enumerate() {
                if *value > usual * LONG {
                    let around = &points[step.saturating_sub(1)..points.len().min(step + 2)];
                    let line = Stroke::new(2.0, LONG_FRAME);
                    self.shapes.push(Shape::line(around.to_vec(), line));
                }
            }
        }
    }

    /// A bar that is a part of a whole.
    fn bar(&mut self, place: Rect, part: f32, tint: Tint) {
        let bar = Rect::from_center_size(place.center(), vec2(place.width(), 5.0));
        let back = Color32::from_white_alpha(0x38);
        self.shapes.push(Shape::rect_filled(bar, 0.0, back));
        let used = Rect::from_min_size(
            bar.min,
            vec2(bar.width() * part.clamp(0.0, 1.0), bar.height()),
        );
        self.shapes.push(Shape::rect_filled(used, 0.0, tint.fill));
    }

    fn full(&mut self, corner: Pos2, sight: &Sight<'_>) {
        let numbers = sight.numbers;
        let left = corner.x + PADDING;
        let mut top = self.head(corner, sight) + 7.0;
        const HEIGHT: f32 = 23.0;
        let parts = &numbers.parts;
        let most = longest(parts);
        let rows = [
            ("CPU", CPU, numbers.cpu, None),
            ("GAME", CPU, None, Some(super::numbers::GAME)),
            ("RENDER", CPU, None, Some(super::numbers::RENDER)),
            ("GPU", GRAPHICS, numbers.gpu, Some(GPU)),
        ];
        let percent = left + 56.0 + 38.0;
        let number = percent + 72.0 - 10.0;
        let last = Rect::from_min_size(pos2(percent + 72.0, top), vec2(SAMPLES as f32, HEIGHT));
        for (index, (name, tint, part, curve)) in rows.into_iter().enumerate() {
            let foot = Self::foot(top, HEIGHT, 14.0);
            let place = last.translate(vec2(0.0, HEIGHT * index as f32));
            self.text(pos2(left, foot), Side::Left, bold(14.0, tint.text), name);
            self.percent(pos2(percent, foot), part);
            if let Some(curve) = curve {
                let style = if most == Some(curve) {
                    bold(14.0, WHITE)
                } else {
                    usual(14.0, GREY)
                };
                if let Some(time) = parts[curve] {
                    self.number(pos2(number, foot), style, &format!("{time:.1}"), "ms");
                }
                let place = place.shrink2(vec2(0.0, 2.0));
                self.curve(place, &sight.curves[curve], PART_TOP, Some(tint), true);
            } else if let Some(part) = part {
                self.bar(place, part, tint);
            }
            top += HEIGHT;
        }
        if let Some((taken, all)) = numbers.memory {
            let foot = Self::foot(top, HEIGHT, 14.0);
            let part = taken as f32 / all.max(1) as f32;
            let gigabytes = format!("{:.1}", taken as f64 / f64::from(1 << 30));
            self.text(
                pos2(left, foot),
                Side::Left,
                bold(14.0, MEMORY.text),
                "VRAM",
            );
            self.percent(pos2(percent, foot), Some(part));
            self.number(pos2(number, foot), usual(14.0, GREY), &gigabytes, "GB");
            self.bar(last.translate(vec2(0.0, HEIGHT * 4.0)), part, MEMORY);
        }
    }

    /// The first line and the large curve. Returns where that ends.
    fn head(&mut self, corner: Pos2, sight: &Sight<'_>) -> f32 {
        let top = corner.y + 7.0;
        let left = corner.x + PADDING;
        let foot = Self::foot(top, 30.0, 28.0);
        self.top(pos2(left, top), foot, [28.0, 16.0, 12.0], 5.0, sight);
        let place = Rect::from_min_size(pos2(left, top + 33.0), vec2(FRAMES as f32, 44.0));
        self.curve(place, sight.curve, FRAME_TOP, None, true);
        place.max.y
    }

    fn percent(&mut self, place: Pos2, part: Option<f32>) {
        if let Some(part) = part {
            let text = format!("{:.0}%", part * 100.0);
            self.text(place, Side::Right, usual(14.0, GREY), &text);
        }
    }

    fn number(&mut self, place: Pos2, style: Style, text: &str, unit: &str) {
        let small = Style {
            size: 12.0,
            ..style
        };
        let width = self.text(place, Side::Right, small, unit);
        let place = pos2(place.x - width - 3.0, place.y);
        self.text(place, Side::Right, style, text);
    }

    /// What the smaller sizes say about the processor and the graphics card. Returns where that ends.
    fn both(&mut self, place: Pos2, gap: f32, numbers: &Numbers) -> f32 {
        let mut left = place.x;
        for (name, tint, part) in [("CPU", CPU, numbers.cpu), ("GPU", GRAPHICS, numbers.gpu)] {
            let Some(part) = part else { continue };
            let at = pos2(left, place.y);
            left += self.text(at, Side::Left, bold(14.0, tint.text), name);
            let text = format!(" {:.0}%", part * 100.0);
            left += self.text(pos2(left, place.y), Side::Left, usual(14.0, WHITE), &text) + gap;
        }
        left - gap
    }

    fn small(&mut self, corner: Pos2, sight: &Sight<'_>) {
        let top = self.head(corner, sight) + 4.0;
        let foot = Self::foot(top, 20.0, 14.0);
        self.both(pos2(corner.x + PADDING, foot), 22.0, sight.numbers);
    }

    fn line(&mut self, corner: Pos2, sight: &Sight<'_>) {
        let top = corner.y + 3.0;
        let foot = Self::foot(top, 24.0, 18.0);
        let start = pos2(corner.x + PADDING, top);
        let end = self.top(start, foot, [18.0, 14.0, 11.0], 4.0, sight);
        let foot = Self::foot(top, 24.0, 14.0);
        let end = self.both(pos2(end + 10.0, foot), 10.0, sight.numbers) + 10.0;
        let place = Rect::from_min_max(
            pos2(end.ceil(), top + 2.0),
            pos2(corner.x + LINE_WIDTH - PADDING, top + 22.0),
        );
        if place.is_positive() {
            self.curve(place, sight.curve, LINE_TOP, None, false);
        }
    }

    /// Returns where each line is.
    fn panel(&mut self, corner: Pos2, panel: &Panel) -> Vec<(Rect, Row)> {
        let mut rows = Vec::new();
        let mut top = corner.y + 5.0;
        let pointer = panel.pointer.map(|[x, y]| pos2(x, y) / self.scale);
        for (row, state) in &panel.switches {
            rows.push(self.row(pos2(corner.x, top), *row, *state, pointer));
            top += ROW;
        }
        let rule = Rect::from_min_size(
            pos2(corner.x + PADDING, top + RULE / 2.0 - 0.5),
            vec2(INNER, 1.0),
        );
        let color = Color32::from_white_alpha(0x33);
        self.shapes.push(Shape::rect_filled(rule, 0.0, color));
        top += RULE;
        for (row, state) in panel.choices {
            rows.push(self.row(pos2(corner.x, top), row, state, pointer));
            top += ROW;
        }
        top += 3.0;
        let place = Rect::from_min_size(pos2(corner.x, top), vec2(WIDTH, HINT_ROW));
        let is_marked = pointer.is_some_and(|pointer| place.contains(pointer));
        let color = if is_marked { WHITE } else { HINT };
        let foot = pos2(corner.x + PADDING, Self::foot(top, HINT_ROW, 11.0));
        self.text(foot, Side::Left, usual(11.0, color), &panel.hint);
        rows.push((place, Row::Key));
        rows
    }

    fn row(&mut self, corner: Pos2, row: Row, state: State, pointer: Option<Pos2>) -> (Rect, Row) {
        let place = Rect::from_min_size(corner, vec2(WIDTH, ROW));
        let can = !matches!(state, State::Cannot(_));
        if pointer.is_some_and(|pointer| place.contains(pointer)) {
            let mark = Color32::from_white_alpha(0x26);
            self.shapes.push(Shape::rect_filled(place, 0.0, mark));
        }
        let foot = Self::foot(corner.y, ROW, 14.0);
        let color = if can { WHITE } else { CANNOT };
        let left = pos2(corner.x + PADDING, foot);
        self.text(left, Side::Left, usual(14.0, color), row.label());
        let (text, color) = match state {
            State::Switch(true) => ("on", ON),
            State::Switch(false) => ("off", OFF),
            State::Cannot(why) => (why, CANNOT),
            State::Choice(name) => {
                self.choice(place, foot, name, pointer);
                return (place, row);
            }
        };
        let right = pos2(place.max.x - PADDING, foot);
        self.text(right, Side::Right, usual(14.0, color), text);
        (place, row)
    }

    /// A name between two arrows. The one that a click would use is brighter.
    fn choice(&mut self, line: Rect, foot: f32, name: &str, pointer: Option<Pos2>) {
        let pointer = pointer.filter(|pointer| line.contains(*pointer));
        let is_back = pointer.map(|pointer| back_of(line).contains(pointer));
        let [left, right] = ARROWS.map(|at| line.min.x + at);
        for (at, arrow, is_marked) in [
            (left, "‹", is_back == Some(true)),
            (right, "›", is_back == Some(false)),
        ] {
            let color = if is_marked { WHITE } else { HINT };
            let style = bold(if is_marked { 18.0 } else { 14.0 }, color);
            let width = self.width(style, arrow);
            self.text(pos2(at - width / 2.0, foot), Side::Left, style, arrow);
        }
        let style = usual(14.0, WHITE);
        let width = self.width(style, name);
        let middle = f32::midpoint(left, right);
        self.text(pos2(middle - width / 2.0, foot), Side::Left, style, name);
    }

    /// An arrow whose tip is there.
    fn pointer(&mut self, tip: Pos2) {
        let shape = |grow: f32| {
            vec![
                tip + vec2(-grow, -2.0 * grow),
                tip + vec2(-grow, 17.0 + 2.0 * grow),
                tip + vec2(12.0 + 2.0 * grow, 12.0 + grow),
            ]
        };
        for (grow, color) in [(1.0, Color32::BLACK), (0.0, WHITE)] {
            self.shapes
                .push(Shape::convex_polygon(shape(grow), color, Stroke::NONE));
        }
    }
}

/// Which of the three holds the frame up, if that is clear.
fn longest(parts: &[Option<f32>; 3]) -> Option<usize> {
    let mut known: Vec<_> = parts
        .iter()
        .enumerate()
        .filter_map(|(index, time)| Some((index, (*time)?)))
        .collect();
    known.sort_by(|(_, a), (_, b)| b.total_cmp(a));
    match known[..] {
        [(index, first), (_, second), ..] if first > second * CLEARLY => Some(index),
        _ => None,
    }
}
