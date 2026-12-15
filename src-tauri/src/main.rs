#![cfg_attr(any(not(debug_assertions), feature = "custom-protocol"), windows_subsystem = "windows")]

fn main() {
    lumina_photo_gallery_lib::run();
}
