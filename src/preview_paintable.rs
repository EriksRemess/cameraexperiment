use crate::EffectMode;
use gtk::gdk;
use gtk::gdk::prelude::*;
use gtk::gdk::subclass::prelude::*;
use gtk::glib;
use gtk::graphene;
use gtk::gsk;
use gtk::prelude::*;
use std::cell::RefCell;

pub(crate) struct PreviewUpdate {
    pub(crate) mode: EffectMode,
    pub(crate) frame_data: Vec<u8>,
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) stride: usize,
    pub(crate) background_data: Option<Vec<u8>>,
    pub(crate) background_width: i32,
    pub(crate) background_height: i32,
    pub(crate) background_stride: usize,
    pub(crate) mask_data: Option<Vec<u8>>,
    pub(crate) mask_width: i32,
    pub(crate) mask_height: i32,
}

#[derive(Default)]
struct PreviewScene {
    frame: Option<gdk::Texture>,
    background: Option<gdk::Texture>,
    image_background: Option<gdk::Texture>,
    mask: Option<gdk::Texture>,
    width: i32,
    height: i32,
    mode: EffectMode,
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct PreviewPaintable {
        pub(super) scene: RefCell<PreviewScene>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for PreviewPaintable {
        const NAME: &'static str = "CameraexperimentPreviewPaintable";
        type Type = super::PreviewPaintable;
        type Interfaces = (gdk::Paintable,);
    }

    impl glib::subclass::object::ObjectImpl for PreviewPaintable {}

    impl PaintableImpl for PreviewPaintable {
        fn current_image(&self) -> gdk::Paintable {
            self.obj().clone().upcast()
        }

        fn flags(&self) -> gdk::PaintableFlags {
            gdk::PaintableFlags::empty()
        }

        fn intrinsic_width(&self) -> i32 {
            self.scene.borrow().width
        }

        fn intrinsic_height(&self) -> i32 {
            self.scene.borrow().height
        }

        fn intrinsic_aspect_ratio(&self) -> f64 {
            let scene = self.scene.borrow();
            if scene.width <= 0 || scene.height <= 0 {
                0.0
            } else {
                scene.width as f64 / scene.height as f64
            }
        }

        fn snapshot(&self, snapshot: &gdk::Snapshot, width: f64, height: f64) {
            // GTK calls the paintable through GtkSnapshot, which exposes the render-node APIs.
            let snapshot = unsafe { snapshot.unsafe_cast_ref::<gtk::Snapshot>() };
            let scene = self.scene.borrow();
            let Some(frame) = scene.frame.as_ref() else {
                return;
            };

            let bounds = graphene::Rect::new(0.0, 0.0, width as f32, height as f32);
            let frame_node = gsk::TextureNode::new(frame, &bounds).upcast();

            let output = match (scene.mode, scene.mask.as_ref()) {
                (EffectMode::Blur, Some(mask)) => {
                    composite_blur(&bounds, &frame_node, scene.background.as_ref(), mask)
                }
                (EffectMode::Green, Some(mask)) => composite_green(&bounds, &frame_node, mask),
                (EffectMode::Transparent, Some(mask)) => {
                    composite_transparent(&bounds, &frame_node, mask)
                }
                (EffectMode::Image, Some(mask)) => {
                    composite_image(&bounds, &frame_node, scene.image_background.as_ref(), mask)
                }
                _ => frame_node,
            };

            snapshot.append_node(&output);
        }
    }

    fn composite_blur(
        bounds: &graphene::Rect,
        frame_node: &gsk::RenderNode,
        background: Option<&gdk::Texture>,
        mask: &gdk::Texture,
    ) -> gsk::RenderNode {
        let mask_node = gsk::TextureNode::new(mask, bounds).upcast();
        let background_node = background
            .map(|background| gsk::TextureNode::new(background, bounds).upcast())
            .unwrap_or_else(|| frame_node.clone());
        let background = gsk::MaskNode::new(&background_node, &mask_node, gsk::MaskMode::InvertedAlpha)
            .upcast();
        let foreground =
            gsk::MaskNode::new(frame_node, &mask_node, gsk::MaskMode::Alpha).upcast();
        gsk::ContainerNode::new(&[background, foreground]).upcast()
    }

    fn composite_green(
        bounds: &graphene::Rect,
        frame_node: &gsk::RenderNode,
        mask: &gdk::Texture,
    ) -> gsk::RenderNode {
        let mask_node = gsk::TextureNode::new(mask, bounds).upcast();
        let green = gdk::RGBA::new(0.0, 0.78, 0.0, 1.0);
        let background = gsk::ColorNode::new(&green, bounds).upcast();
        let masked_background =
            gsk::MaskNode::new(&background, &mask_node, gsk::MaskMode::InvertedAlpha)
                .upcast();
        let foreground =
            gsk::MaskNode::new(frame_node, &mask_node, gsk::MaskMode::Alpha).upcast();
        gsk::ContainerNode::new(&[masked_background, foreground]).upcast()
    }

    fn composite_image(
        bounds: &graphene::Rect,
        frame_node: &gsk::RenderNode,
        background: Option<&gdk::Texture>,
        mask: &gdk::Texture,
    ) -> gsk::RenderNode {
        let mask_node = gsk::TextureNode::new(mask, bounds).upcast();
        let background_node = background
            .map(|background| gsk::TextureNode::new(background, bounds).upcast())
            .unwrap_or_else(|| {
                let gray = gdk::RGBA::new(0.45, 0.45, 0.45, 1.0);
                gsk::ColorNode::new(&gray, bounds).upcast()
            });
        let masked_background =
            gsk::MaskNode::new(&background_node, &mask_node, gsk::MaskMode::InvertedAlpha)
                .upcast();
        let foreground =
            gsk::MaskNode::new(frame_node, &mask_node, gsk::MaskMode::Alpha).upcast();
        gsk::ContainerNode::new(&[masked_background, foreground]).upcast()
    }

    fn composite_transparent(
        bounds: &graphene::Rect,
        frame_node: &gsk::RenderNode,
        mask: &gdk::Texture,
    ) -> gsk::RenderNode {
        let mask_node = gsk::TextureNode::new(mask, bounds).upcast();
        gsk::MaskNode::new(frame_node, &mask_node, gsk::MaskMode::Alpha).upcast()
    }
}

glib::wrapper! {
    pub struct PreviewPaintable(ObjectSubclass<imp::PreviewPaintable>) @implements gdk::Paintable;
}

impl PreviewPaintable {
    pub(crate) fn new() -> Self {
        glib::Object::new()
    }

    pub(crate) fn set_image_background(&self, texture: Option<gdk::Texture>) {
        self.imp().scene.borrow_mut().image_background = texture;
        self.invalidate_contents();
    }

    pub(crate) fn update(&self, update: PreviewUpdate) {
        let frame = texture_from_rgb(
            update.width,
            update.height,
            update.stride,
            update.frame_data,
        );
        let background = update.background_data.map(|background_data| {
            texture_from_rgb(
                update.background_width,
                update.background_height,
                update.background_stride,
                background_data,
            )
        });
        let mask = update
            .mask_data
            .map(|mask_data| texture_from_alpha(update.mask_width, update.mask_height, mask_data));

        let size_changed = {
            let imp = self.imp();
            let mut scene = imp.scene.borrow_mut();
            let changed = scene.width != update.width || scene.height != update.height;
            scene.frame = Some(frame);
            scene.background = background;
            scene.mask = mask;
            scene.width = update.width;
            scene.height = update.height;
            scene.mode = update.mode;
            changed
        };

        if size_changed {
            self.invalidate_size();
        }
        self.invalidate_contents();
    }
}

impl Default for PreviewPaintable {
    fn default() -> Self {
        Self::new()
    }
}

fn texture_from_rgb(width: i32, height: i32, stride: usize, data: Vec<u8>) -> gdk::Texture {
    let bytes = glib::Bytes::from_owned(data);
    gdk::MemoryTexture::new(width, height, gdk::MemoryFormat::R8g8b8, &bytes, stride).upcast()
}

fn texture_from_alpha(width: i32, height: i32, data: Vec<u8>) -> gdk::Texture {
    let bytes = glib::Bytes::from_owned(data);
    gdk::MemoryTexture::new(width, height, gdk::MemoryFormat::A8, &bytes, width as usize).upcast()
}
