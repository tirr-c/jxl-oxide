use std::io::Cursor;

// An LF frame of level 4 used to be looked up past the end of the LF frame table.
#[test]
fn render_loading_frame_with_lf_level_4() {
    let data: [u8; 15] = [
        0xff, 0x0a, 0xcb, 0x40, 0x24, 0x8a, 0x61, 0xbe, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x08, 0xc4,
    ];
    let mut image = jxl_oxide::JxlImage::builder()
        .read(Cursor::new(data))
        .unwrap();

    assert!(image.render_loading_frame().is_err());
}
