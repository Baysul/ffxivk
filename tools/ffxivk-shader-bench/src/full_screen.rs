//! A vertex shader, as SPIR-V, whose one triangle covers the whole viewport and gives a pixel shader smooth inputs.

/// Four 32-bit floats go to each location below `locations`.
pub fn vertex_shader(locations: u32) -> Vec<u32> {
    // Numbers for results that everything refers to; the rest are handed out below.
    const MAIN: u32 = 1;
    const INDEX: u32 = 2;
    const POSITION: u32 = 3;
    const FIRST_OUTPUT: u32 = 4;
    let mut next = FIRST_OUTPUT + locations;
    let mut new = || {
        next += 1;
        next - 1
    };
    let outputs: Vec<u32> = (0..locations).map(|at| FIRST_OUTPUT + at).collect();
    let mut code = Code(vec![0x0723_0203, 0x0001_0300, 0, 0, 0]);

    // OpCapability Shader, OpMemoryModel Logical GLSL450, OpEntryPoint Vertex "main".
    code.add(17, &[1]);
    code.add(14, &[0, 1]);
    let main = u32::from_le_bytes(*b"main");
    code.add(
        15,
        &[&[0, MAIN, main, 0, INDEX, POSITION], &outputs[..]].concat(),
    );
    // OpDecorate: the built-ins VertexIndex and Position, and the locations.
    code.add(71, &[INDEX, 11, 42]);
    code.add(71, &[POSITION, 11, 0]);
    for (location, output) in (0..).zip(&outputs) {
        code.add(71, &[*output, 30, location]);
    }

    let [void, function, int, float, vector] = [(); 5].map(|()| new());
    code.add(19, &[void]);
    code.add(33, &[function, void]);
    code.add(21, &[int, 32, 0]);
    code.add(22, &[float, 32]);
    code.add(23, &[vector, float, 4]);
    let [input_int, output_vector] = [(); 2].map(|()| new());
    code.add(32, &[input_int, 1, int]);
    code.add(32, &[output_vector, 3, vector]);
    code.add(59, &[input_int, INDEX, 1]);
    for output in [&[POSITION], &outputs[..]].concat() {
        code.add(59, &[output_vector, output, 3]);
    }
    let [one, two, half, one_float] = [(); 4].map(|()| new());
    code.add(43, &[int, one, 1]);
    code.add(43, &[int, two, 2]);
    code.add(43, &[float, half, 0.5_f32.to_bits()]);
    code.add(43, &[float, one_float, 1_f32.to_bits()]);
    let mut constant = |code: &mut Code, values: [f32; 4]| {
        let parts = values.map(|value| {
            let part = new();
            code.add(43, &[float, part, value.to_bits()]);
            part
        });
        let whole = new();
        code.add(44, &[&[vector, whole], &parts[..]].concat());
        whole
    };
    let scale = constant(&mut code, [2.0, 2.0, 0.0, 0.0]);
    let offset = constant(&mut code, [-1.0, -1.0, 0.5, 1.0]);
    // Every number has its own slope and offset, and none of them is the same everywhere.
    let ramps: Vec<_> = (0..locations)
        .map(|location| {
            let number = |component: u8, step: f32| {
                ((location * 4) as f32 + f32::from(component) + 1.0) * step % 1.0
            };
            let slopes = [0, 1, 2, 3].map(|component| 0.25 + number(component, 0.618));
            let offsets = [0, 1, 2, 3].map(|component| 0.5 * number(component, 0.377));
            (constant(&mut code, slopes), constant(&mut code, offsets))
        })
        .collect();

    let label = new();
    code.add(54, &[void, MAIN, 0, function]);
    code.add(248, &[label]);
    // x = (index & 1) * 2 and y = index & 2: (0, 0), (2, 0) and (0, 2).
    let [index, low, x_int, y_int, x, y, corner] = [(); 7].map(|()| new());
    code.add(61, &[int, index, INDEX]);
    code.add(199, &[int, low, index, one]);
    code.add(196, &[int, x_int, low, one]);
    code.add(199, &[int, y_int, index, two]);
    code.add(112, &[float, x, x_int]);
    code.add(112, &[float, y, y_int]);
    code.add(80, &[vector, corner, x, y, x, y]);
    for (output, (slope, offset)) in [(POSITION, (scale, offset))]
        .into_iter()
        .chain(outputs.iter().copied().zip(ramps))
    {
        let [scaled, moved] = [(); 2].map(|()| new());
        code.add(133, &[vector, scaled, corner, slope]);
        code.add(129, &[vector, moved, scaled, offset]);
        code.add(62, &[output, moved]);
    }
    code.add(253, &[]);
    code.add(56, &[]);
    code.0[3] = new();
    code.0
}

struct Code(Vec<u32>);

impl Code {
    fn add(&mut self, opcode: u32, operands: &[u32]) {
        self.0.push((operands.len() as u32 + 1) << 16 | opcode);
        self.0.extend_from_slice(operands);
    }
}
