// SPDX-License-Identifier: GPL-3.0-only

//! Tiled monitors.
//!
//! Some panels are driven by more than one stream and show up as several DRM
//! connectors, each with its own CRTC. The kernel describes the layout of such a
//! panel in the immutable `TILE` property of every connector, e.g.
//! `1:1:2:1:0:0:2560:2160`. All connectors of one tile group are combined into a
//! single output:
//!
//! * The tile at `(0, 0)` keeps its [`Output`]. It is what clients see and what
//!   workspaces, layers and input are laid out on. Its modes are the combined
//!   modes of the group.
//! * The other tiles keep their per-connector [`Output`] as well, but are never
//!   exposed. They only carry what is needed to drive their part of the picture.
//!
//! Every tile has its own KMS surface, which draws the rectangle of the combined
//! output that belongs to the tile.

use anyhow::{Context, Result};
use cosmic_comp_config::output::comp::{OutputConfig, OutputState};
use smithay::{
    backend::renderer::element::{
        Element,
        utils::{Relocate, RelocateRenderElement},
    },
    output::{Mode, Output, WeakOutput},
    reexports::drm::control::{Device as ControlDevice, ModeTypeFlags, connector, property},
    utils::{Physical, Point, Rectangle, Size, Transform},
};
use std::sync::Mutex;

use super::drm_helpers;

/// Contents of the kernel's `TILE` connector property.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileInfo {
    /// Id shared by all connectors of one panel.
    pub group_id: u32,
    /// Number of tiles across the whole panel.
    pub max_h_tiles: u32,
    /// Number of tiles down the whole panel.
    pub max_v_tiles: u32,
    /// Column of this connector's tile, starting at 0.
    pub loc_h_tile: u32,
    /// Row of this connector's tile, starting at 0.
    pub loc_v_tile: u32,
    /// Pixel size of this connector's tile.
    pub size: Size<i32, Physical>,
}

impl TileInfo {
    /// Parses the `TILE` property, which is
    /// `group-id:flags:max-h:max-v:h-loc:v-loc:width:height`.
    pub fn parse(blob: &[u8]) -> Option<Self> {
        let blob = String::from_utf8_lossy(blob);
        let blob = blob.trim_end_matches('\0');
        let fields = blob
            .split(':')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        let [
            group_id,
            _flags,
            max_h_tiles,
            max_v_tiles,
            loc_h_tile,
            loc_v_tile,
            w,
            h,
        ] = fields.try_into().ok()?;

        let size = Size::from((w as i32, h as i32));
        (group_id != 0 && size.w > 0 && size.h > 0).then_some(Self {
            group_id,
            max_h_tiles,
            max_v_tiles,
            loc_h_tile,
            loc_v_tile,
            size,
        })
    }

    /// Whether this connector drives the tile at `(0, 0)`.
    pub fn is_origin(&self) -> bool {
        self.loc_h_tile == 0 && self.loc_v_tile == 0
    }
}

/// The kernel's description of how `connector` takes part in a tiled panel.
///
/// `None` if the connector is not tiled.
pub fn kernel_tile_info(
    drm: &impl ControlDevice,
    conn: connector::Handle,
) -> Result<Option<TileInfo>> {
    let (value_type, value) = drm_helpers::get_property_val(drm, conn, "TILE")
        .context("Connector has no TILE property")?;
    match value_type.convert_value(value) {
        property::Value::Blob(blob) if blob != 0 => {
            let data = drm
                .get_property_blob(blob)
                .context("Failed to read the TILE property")?;
            Ok(TileInfo::parse(&data))
        }
        _ => Ok(None),
    }
}

/// How connectors are combined into tiled monitors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileSource {
    /// The kernel's `TILE` property decides.
    Kernel,
    /// Connectors are never combined.
    None,
    /// The named connectors form one output, from left to right.
    Connectors(Vec<String>),
}

/// The value of the environment variable `COSMIC_COMBINE_OUTPUTS`.
///
/// * unset or `auto`: the kernel's `TILE` property decides.
/// * `off`: connectors are never combined.
/// * a list of connectors, e.g. `DP-1,DP-2`: they form one output, from left to
///   right. For panels the kernel does not describe as tiled.
pub fn combine_outputs() -> TileSource {
    std::env::var("COSMIC_COMBINE_OUTPUTS")
        .ok()
        .and_then(|value| parse_combine_outputs(&value))
        .unwrap_or(TileSource::Kernel)
}

fn parse_combine_outputs(value: &str) -> Option<TileSource> {
    match value.trim() {
        "" | "auto" => Some(TileSource::Kernel),
        "off" | "none" | "false" => Some(TileSource::None),
        connectors => {
            let connectors = connectors
                .split(',')
                .map(str::trim)
                .filter(|connector| !connector.is_empty())
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>();
            (connectors.len() > 1).then_some(TileSource::Connectors(connectors))
        }
    }
}

/// One connector of a [`TileGroup`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tile {
    pub connector: connector::Handle,
    // The primary owns the group through its user data. Never retain it here.
    pub output: WeakOutput,
    /// Column of the tile within the panel, starting at 0.
    pub h_loc: u32,
    /// Row of the tile within the panel, starting at 0.
    pub v_loc: u32,
}

/// A complete tile group, kept on the output of its `(0, 0)` tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileGroup {
    /// Pixel size of every tile.
    pub tile_size: Size<i32, Physical>,
    /// All tiles of the panel in row-major order, so the one at `(0, 0)` is first.
    pub tiles: std::sync::Arc<[Tile]>,
}

impl TileGroup {
    /// Combines the connectors that carry one tile group.
    ///
    /// The group is only valid if exactly as many connectors as the panel has tiles
    /// are given, all describe the same layout and every tile location occurs once.
    pub fn new(
        tiles: impl IntoIterator<Item = (connector::Handle, Output, TileInfo)>,
    ) -> Option<Self> {
        let mut tiles = tiles.into_iter().collect::<Vec<_>>();
        let origin = tiles
            .iter()
            .find_map(|(_, _, info)| info.is_origin().then_some(*info))?;
        let count = origin.max_h_tiles.checked_mul(origin.max_v_tiles)?;
        if count as usize != tiles.len() {
            return None;
        }
        // Both the raw panel and each tile offset must fit in physical coordinates.
        origin
            .size
            .w
            .checked_mul(origin.max_h_tiles.try_into().ok()?)?;
        origin
            .size
            .h
            .checked_mul(origin.max_v_tiles.try_into().ok()?)?;

        let mut locations = vec![false; tiles.len()];
        let mut group = Vec::with_capacity(tiles.len());
        for (connector, output, info) in tiles.drain(..) {
            let same_layout = info.group_id == origin.group_id
                && info.max_h_tiles == origin.max_h_tiles
                && info.max_v_tiles == origin.max_v_tiles
                && info.size == origin.size;
            if !same_layout
                || group.iter().any(|tile: &Tile| tile.connector == connector)
                || info.loc_h_tile >= origin.max_h_tiles
                || info.loc_v_tile >= origin.max_v_tiles
            {
                return None;
            }
            let location = (info.loc_h_tile + info.loc_v_tile * origin.max_h_tiles) as usize;
            if std::mem::replace(&mut locations[location], true) {
                return None;
            }
            group.push(Tile {
                connector,
                output: output.downgrade(),
                h_loc: info.loc_h_tile,
                v_loc: info.loc_v_tile,
            });
        }
        group.sort_unstable_by_key(|tile| (tile.v_loc, tile.h_loc));

        Some(TileGroup {
            tile_size: origin.size,
            tiles: group.into(),
        })
    }

    /// Number of tiles across and down the panel.
    pub fn grid(&self) -> (u32, u32) {
        (
            self.tiles.iter().filter(|tile| tile.v_loc == 0).count() as u32,
            self.tiles.iter().filter(|tile| tile.h_loc == 0).count() as u32,
        )
    }

    /// Pixel size of the whole panel.
    pub fn size(&self) -> Size<i32, Physical> {
        let (h, v) = self.grid();
        (self.tile_size.w * h as i32, self.tile_size.h * v as i32).into()
    }

    /// The part of the combined output that is shown on the tile at `h_loc`, `v_loc`.
    pub fn rect(&self, h_loc: u32, v_loc: u32) -> Rectangle<i32, Physical> {
        Rectangle::new(
            (
                h_loc as i32 * self.tile_size.w,
                v_loc as i32 * self.tile_size.h,
            )
                .into(),
            self.tile_size,
        )
    }
}

/// A mode of a connector, reduced to what combining modes needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileMode {
    pub size: Size<i32, Physical>,
    /// Refresh rate in millihertz.
    pub refresh: u32,
    pub preferred: bool,
}

struct CombinedMode {
    mode: Mode,
    preferred: bool,
}

/// The modes the whole panel can be driven in, the preferred one first.
///
/// A tile mode can only be combined if every other tile has a mode of the same size
/// and refresh rate. The preferred combined mode is the one that is the preferred
/// mode on every tile, or failing that the one with the highest refresh rate.
pub fn combine_modes(tiles: &[Vec<TileMode>], group: &TileGroup) -> Vec<Mode> {
    let Some(modes) = tiles.first() else {
        return Vec::new();
    };

    let mut combined: Vec<CombinedMode> = Vec::new();
    for mode in modes.iter().filter(|mode| mode.size == group.tile_size) {
        let mut preferred = mode.preferred;
        let mut complete = true;
        for other_modes in &tiles[1..] {
            match other_modes
                .iter()
                .find(|other| other.size == group.tile_size && other.refresh == mode.refresh)
            {
                Some(other) => preferred &= other.preferred,
                None => {
                    complete = false;
                    break;
                }
            }
        }
        if !complete {
            continue;
        }

        let mode = Mode {
            size: group.size(),
            refresh: mode.refresh as i32,
        };
        if !combined.iter().any(|combined| combined.mode == mode) {
            combined.push(CombinedMode { mode, preferred });
        }
    }

    let preferred = combined.iter().position(|combined| combined.preferred);
    let fastest = combined
        .iter()
        .enumerate()
        .reduce(|best, next| {
            if next.1.mode.refresh > best.1.mode.refresh {
                next
            } else {
                best
            }
        })
        .map(|(index, _)| index);
    if let Some(index) = preferred.or(fastest) {
        combined.swap(0, index);
    }
    combined.into_iter().map(|combined| combined.mode).collect()
}

/// The combined modes of `group`, read from its connectors.
pub fn combined_modes(drm: &impl ControlDevice, group: &TileGroup) -> Result<Vec<Mode>> {
    let mut tiles = Vec::with_capacity(group.tiles.len());
    for tile in group.tiles.iter() {
        let modes = drm
            .get_connector(tile.connector, false)
            .with_context(|| format!("Failed to query modes of {:?}", tile.connector))?
            .modes()
            .iter()
            .map(|mode| {
                let (w, h) = mode.size();
                TileMode {
                    size: (w as i32, h as i32).into(),
                    refresh: drm_helpers::calculate_refresh_rate(*mode),
                    preferred: mode.mode_type().contains(ModeTypeFlags::PREFERRED),
                }
            })
            .collect();
        tiles.push(modes);
    }
    Ok(combine_modes(&tiles, group))
}

/// Replaces the modes of `output` with the combined modes of its tile group.
pub fn set_combined_modes(output: &Output, modes: &[Mode]) {
    for mode in output.modes() {
        if !modes.contains(&mode) {
            output.delete_mode(mode);
        }
    }
    for mode in modes {
        output.add_mode(*mode);
    }
    let Some(preferred) = modes.first().copied() else {
        return;
    };
    output.set_preferred(preferred);
    if output
        .current_mode()
        .is_none_or(|mode| !modes.contains(&mode))
    {
        output.change_current_state(Some(preferred), None, None, None);
    }
}

/// `config` with the mode of a single tile in place of the combined mode.
pub fn with_tile_mode(group: &TileGroup, config: &OutputConfig) -> OutputConfig {
    let mut config = config.clone();
    config.mode = ((group.tile_size.w, group.tile_size.h), config.mode.1);
    config
}

/// Replaces a mode of a single tile in `config` with a combined mode of `group`.
///
/// This happens to a configuration that was saved while the tiles of `group` were
/// separate outputs. The refresh rate is kept if the panel has it, the scale is left
/// alone as combining doesn't change the density of the panel.
pub fn without_tile_mode(output: &Output, group: &TileGroup, config: &mut OutputConfig) {
    let size = group.size();
    let combined = output.modes();
    let refresh = config.mode.1.filter(|refresh| {
        combined.contains(
            &(Mode {
                size,
                refresh: *refresh as i32,
            }),
        )
    });
    config.mode = (
        (size.w, size.h),
        refresh.or_else(|| output.preferred_mode().map(|mode| mode.refresh as u32)),
    );
}

/// Retain the saved scale, transform and placement while only one stream is
/// available. Sending the full panel mode to this CRTC would fail the entire
/// configuration and reset all displays to defaults.
pub fn use_available_tile_mode(output: &Output, config: &mut OutputConfig) -> bool {
    if tile_state(output) != TileState::Incomplete
        || output
            .modes()
            .iter()
            .any(|mode| mode.size == config.mode.0.into())
    {
        return false;
    }
    let Some(mode) = output.preferred_mode() else {
        return false;
    };
    config.mode = ((mode.size.w, mode.size.h), Some(mode.refresh as u32));
    true
}

/// Makes `member`, a tile that is not shown to clients, follow the combined output.
pub fn derive_member_config(group: &TileGroup, member: &mut OutputConfig, primary: &OutputConfig) {
    let max_bpc = member.max_bpc;
    *member = OutputConfig {
        enabled: if primary.enabled == OutputState::Disabled {
            OutputState::Disabled
        } else {
            OutputState::Enabled
        },
        // Every connector keeps its own.
        max_bpc,
        xwayland_primary: false,
        ..with_tile_mode(group, primary)
    };
}

/// The role of an output within a tile group, kept in the output's user data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileState {
    /// The output is not part of a tile group.
    None,
    /// A stream of a panel whose other streams have not all arrived yet.
    /// It is usable on its own, but shares a saved layout key with the panel.
    Incomplete,
    /// The output stands for a whole panel and is the group's `(0, 0)` tile.
    Group(TileGroup),
    /// The output is a tile of the group that `primary` stands for. It is never
    /// exposed to clients.
    Member {
        primary: WeakOutput,
        h_loc: u32,
        v_loc: u32,
    },
}

/// User data of an output holding its [`TileState`].
pub struct OutputTileState(pub Mutex<TileState>);

/// The role of `output` within a tile group.
pub fn tile_state(output: &Output) -> TileState {
    output
        .user_data()
        .get::<OutputTileState>()
        .map(|state| state.0.lock().unwrap().clone())
        .unwrap_or(TileState::None)
}

/// Sets the role of `output` within a tile group.
pub fn set_tile_state(output: &Output, state: TileState) {
    let user_data = output.user_data();
    user_data.insert_if_missing_threadsafe(|| OutputTileState(Mutex::new(TileState::None)));
    *user_data
        .get::<OutputTileState>()
        .unwrap()
        .0
        .lock()
        .unwrap() = state;
}

/// The tile group `output` stands for, if it is the `(0, 0)` tile of one.
pub fn tile_group(output: &Output) -> Option<TileGroup> {
    match tile_state(output) {
        TileState::Group(group) => Some(group),
        _ => None,
    }
}

/// The output clients see for the panel that `output` is a tile of.
pub fn tile_primary(output: &Output) -> Option<Output> {
    match tile_state(output) {
        TileState::Member { primary, .. } => primary.upgrade(),
        _ => None,
    }
}

/// What a surface draws when its output is part of a tile group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileRenderInfo {
    /// The output clients see for the whole panel.
    pub output: Output,
    /// Size of the whole panel.
    pub panel: Size<i32, Physical>,
    /// The part of the panel this surface drives, from its top left corner.
    pub rect: Rectangle<i32, Physical>,
    /// Whether the surface belongs to that output itself, i.e. to the `(0, 0)` tile.
    ///
    /// Only this surface acts on behalf of the output towards clients: frame
    /// callbacks, presentation feedback, dmabuf feedback and screencopy.
    pub primary: bool,
}

impl TileRenderInfo {
    /// What a surface for `output` draws, if `output` is part of a tile group.
    pub fn for_output(output: &Output) -> Option<Self> {
        match tile_state(output) {
            TileState::None | TileState::Incomplete => None,
            TileState::Group(group) => Some(Self {
                panel: group.size(),
                rect: group.rect(0, 0),
                output: output.clone(),
                primary: true,
            }),
            TileState::Member {
                primary,
                h_loc,
                v_loc,
            } => {
                let output = primary.upgrade()?;
                let group = tile_group(&output)?;
                Some(Self {
                    panel: group.size(),
                    rect: group.rect(h_loc, v_loc),
                    output,
                    primary: false,
                })
            }
        }
    }

    /// The part of the picture of the combined output this surface draws.
    ///
    /// The picture is laid out like the combined output. The compositor draws it onto
    /// the panel with the inverse of `transform`, the output's current transform; this
    /// undoes that for the rectangle of the tile.
    pub fn region(&self, transform: Transform) -> Rectangle<i32, Physical> {
        invert_transform_rect_in(transform.invert(), self.rect, &self.panel)
    }
}

/// Translate in physical pixels after scaling. Smithay clips against the CRTC
/// and forwards cursor kind and underlying storage through the relocation.
pub fn relocate<E: Element>(element: E, origin: Point<i32, Physical>) -> RelocateRenderElement<E> {
    RelocateRenderElement::from_element(element, (-origin.x, -origin.y), Relocate::Relative)
}

/// The rectangle within `area` that `transform` maps onto `rect`.
///
/// This undoes [`Transform::transform_rect_in`]: the flipped 90° transformations map
/// rectangles onto themselves when applied twice, all others are undone by
/// [`Transform::invert`].
fn invert_transform_rect_in(
    transform: Transform,
    rect: Rectangle<i32, Physical>,
    area: &Size<i32, Physical>,
) -> Rectangle<i32, Physical> {
    if matches!(transform, Transform::Flipped90 | Transform::Flipped270) {
        transform
    } else {
        transform.invert()
    }
    .transform_rect_in(rect, area)
}

#[cfg(test)]
pub(crate) mod test {
    use super::{
        TileGroup, TileInfo, TileMode, TileRenderInfo, TileSource, TileState, combine_modes,
        derive_member_config, parse_combine_outputs, set_combined_modes, set_tile_state,
        tile_group, tile_primary, tile_state, use_available_tile_mode, without_tile_mode,
    };
    use cosmic_comp_config::output::comp::{AdaptiveSync, OutputConfig, OutputState, TransformDef};
    use smithay::{
        output::{Mode, Output, PhysicalProperties, Subpixel},
        reexports::drm::control::connector,
        utils::{Physical, Point, Rectangle, Size, Transform},
    };
    use std::num::NonZeroU32;

    pub(crate) fn output(name: &str) -> Output {
        Output::new(
            name.into(),
            PhysicalProperties {
                size: (0, 0).into(),
                subpixel: Subpixel::Unknown,
                make: String::new(),
                model: String::new(),
                serial_number: String::new(),
            },
        )
    }

    fn info(loc: (u32, u32), grid: (u32, u32)) -> TileInfo {
        TileInfo {
            group_id: 7,
            max_h_tiles: grid.0,
            max_v_tiles: grid.1,
            loc_h_tile: loc.0,
            loc_v_tile: loc.1,
            size: (2560, 2160).into(),
        }
    }

    fn handle(id: u32) -> connector::Handle {
        connector::Handle::from(NonZeroU32::new(id).unwrap())
    }

    fn group(tiles: &[(u32, Output, TileInfo)]) -> Option<TileGroup> {
        TileGroup::new(
            tiles
                .iter()
                .map(|(id, output, info)| (handle(*id), output.clone(), *info)),
        )
    }

    #[test]
    fn test_parse_tile() {
        let tile = TileInfo::parse(b"1:1:2:1:1:0:2560:2160\0").unwrap();
        assert_eq!(tile.group_id, 1);
        assert_eq!((tile.max_h_tiles, tile.max_v_tiles), (2, 1));
        assert_eq!((tile.loc_h_tile, tile.loc_v_tile), (1, 0));
        assert_eq!(tile.size, Size::from((2560, 2160)));
        assert!(!tile.is_origin());

        assert!(
            TileInfo::parse(b"1:1:2:1:0:0:2560:2160")
                .unwrap()
                .is_origin()
        );

        for blob in [
            &b""[..],
            b"\0",
            b"1:1:2:1:0:0",
            b"1:1:2:1:0:0:2560:2160:9",
            b"0:1:2:1:0:0:2560:2160",
            b"1:1:2:1:0:0:0:2160",
            b"x:1:2:1:0:0:2560:2160",
            b"-1:1:2:1:0:0:2560:2160",
        ] {
            assert!(TileInfo::parse(blob).is_none(), "{blob:?}");
        }
    }

    #[test]
    fn test_parse_combine_outputs() {
        assert_eq!(parse_combine_outputs(" auto "), Some(TileSource::Kernel));
        assert_eq!(parse_combine_outputs(""), Some(TileSource::Kernel));
        assert_eq!(parse_combine_outputs("off"), Some(TileSource::None));
        assert_eq!(
            parse_combine_outputs("DP-1, DP-2 ,"),
            Some(TileSource::Connectors(vec![
                "DP-1".to_string(),
                "DP-2".to_string()
            ]))
        );
        // A single connector is no group.
        assert_eq!(parse_combine_outputs("DP-1"), None);
    }

    #[test]
    fn test_tile_group() {
        let (origin, right, bottom, corner) = (
            output("origin"),
            output("right"),
            output("bottom"),
            output("corner"),
        );

        // Tiles are kept in row-major order, so the origin comes first.
        let row = group(&[
            (1, right.clone(), info((1, 0), (2, 1))),
            (2, origin.clone(), info((0, 0), (2, 1))),
        ])
        .unwrap();
        assert_eq!(row.tiles[0].output, origin);
        assert_eq!(row.tiles[1].output, right);
        assert_eq!(row.grid(), (2, 1));
        assert_eq!(row.size(), Size::from((5120, 2160)));
        assert_eq!(
            row.rect(1, 0),
            Rectangle::new(
                Point::<_, Physical>::from((2560, 0)),
                Size::from((2560, 2160))
            )
        );

        // A missing tile, a duplicated, unknown or out-of-range location and
        // layouts that disagree are no group, and neither is a group without a
        // `(0, 0)` tile.
        assert!(group(&[(2, origin.clone(), info((0, 0), (2, 1)))]).is_none());
        assert!(
            group(&[
                (1, origin.clone(), info((0, 0), (2, 1))),
                (2, right.clone(), info((0, 0), (2, 1))),
            ])
            .is_none()
        );
        assert!(
            group(&[
                (1, origin.clone(), info((0, 0), (2, 1))),
                (2, right.clone(), info((2, 0), (2, 1))),
            ])
            .is_none()
        );
        assert!(
            group(&[
                (1, origin.clone(), info((1, 0), (2, 2))),
                (2, right.clone(), info((1, 1), (2, 2))),
                (3, bottom.clone(), info((1, 0), (2, 2))),
                (4, corner.clone(), info((0, 1), (2, 2))),
            ])
            .is_none()
        );
        assert!(group(&[(1, origin.clone(), info((0, 0), (u32::MAX, u32::MAX)),)]).is_none());

        for differing in [
            TileInfo {
                group_id: 8,
                ..info((1, 0), (2, 1))
            },
            TileInfo {
                max_v_tiles: 2,
                ..info((1, 0), (2, 1))
            },
            TileInfo {
                size: (1920, 2160).into(),
                ..info((1, 0), (2, 1))
            },
        ] {
            assert!(
                group(&[
                    (1, origin.clone(), info((0, 0), (2, 1))),
                    (2, right.clone(), differing),
                ])
                .is_none()
            );
        }

        // Two rows and two columns.
        let square = group(&[
            (1, origin.clone(), info((0, 0), (2, 2))),
            (2, corner.clone(), info((1, 1), (2, 2))),
            (3, right.clone(), info((1, 0), (2, 2))),
            (4, bottom.clone(), info((0, 1), (2, 2))),
        ])
        .unwrap();
        assert_eq!(square.grid(), (2, 2));
        assert_eq!(square.size(), Size::from((5120, 4320)));
        assert_eq!(
            square
                .tiles
                .iter()
                .map(|tile| tile.output.upgrade().unwrap())
                .collect::<Vec<_>>(),
            [origin, right, bottom, corner]
        );
    }

    fn mode(size: (i32, i32), refresh: u32, preferred: bool) -> TileMode {
        TileMode {
            size: size.into(),
            refresh,
            preferred,
        }
    }

    #[test]
    fn test_combine_modes() {
        let output = output("output");
        let group = group(&[
            (1, output.clone(), info((0, 0), (2, 1))),
            (2, output.clone(), info((1, 0), (2, 1))),
        ])
        .unwrap();

        // Only modes of the size of a tile that every tile has with the same refresh
        // rate can be combined, and a mode is preferred only if it is on every tile.
        let left = vec![
            mode((2560, 2160), 59_978, true),
            mode((3440, 1440), 59_987, true),
            mode((1024, 768), 70_074, false),
            mode((640, 480), 59_940, false),
        ];
        let right = vec![
            mode((2560, 2160), 59_978, false),
            mode((1024, 768), 70_074, false),
            mode((640, 480), 75_000, false),
        ];
        assert_eq!(
            combine_modes(&[left, right], &group),
            vec![Mode {
                size: (5120, 2160).into(),
                refresh: 59_978,
            }]
        );

        assert!(combine_modes(&[Vec::new(), Vec::new()], &group).is_empty());
        assert!(combine_modes(&[], &group).is_empty());

        // Without a mode that is preferred on every tile, the fastest one is.
        let modes = combine_modes(
            &[
                vec![
                    mode((2560, 2160), 30_000, true),
                    mode((2560, 2160), 60_000, false),
                ],
                vec![
                    mode((2560, 2160), 60_000, false),
                    mode((2560, 2160), 30_000, false),
                ],
            ],
            &group,
        );
        assert_eq!(
            modes.iter().map(|mode| mode.refresh).collect::<Vec<_>>(),
            [60_000, 30_000]
        );
    }

    #[test]
    fn test_tile_regions() {
        let output = output("output");
        let group = group(&[
            (1, output.clone(), info((0, 0), (2, 2))),
            (2, output.clone(), info((1, 0), (2, 2))),
            (3, output.clone(), info((0, 1), (2, 2))),
            (4, output.clone(), info((1, 1), (2, 2))),
        ])
        .unwrap();
        let panel = group.size();

        for transform in [
            Transform::Normal,
            Transform::_90,
            Transform::_180,
            Transform::_270,
            Transform::Flipped,
            Transform::Flipped90,
            Transform::Flipped180,
            Transform::Flipped270,
        ] {
            let picture = transform.transform_size(panel);
            let crops = group
                .tiles
                .iter()
                .map(|tile| {
                    let render = TileRenderInfo {
                        output: output.clone(),
                        panel,
                        rect: group.rect(tile.h_loc, tile.v_loc),
                        primary: tile.h_loc == 0 && tile.v_loc == 0,
                    };
                    let crop = render.region(transform);
                    // DrmCompositor applies the inverse transform to the raw CRTC mode.
                    assert_eq!(
                        crop.size,
                        transform.invert().transform_size(group.tile_size)
                    );

                    // Placing the cropped picture on the tile the way the compositor
                    // places elements on an output with this transform shows exactly
                    // the rectangle of the panel the tile drives.
                    assert_eq!(
                        transform.invert().transform_rect_in(crop, &picture),
                        render.rect
                    );
                    assert!(Rectangle::from_size(picture).contains_rect(crop));
                    crop
                })
                .collect::<Vec<_>>();

            // Together the tiles show the whole picture and nothing twice.
            let mut rest = crops.iter();
            while let Some(crop) = rest.next() {
                assert!(
                    rest.clone()
                        .all(|other| crop.intersection(*other).is_none())
                );
            }
            assert_eq!(
                crops
                    .iter()
                    .map(|crop| crop.size.w * crop.size.h)
                    .sum::<i32>(),
                picture.w * picture.h
            );
        }

        // Untransformed, a tile shows the part of the picture at its own place.
        let render = TileRenderInfo {
            output: output.clone(),
            panel,
            rect: group.rect(1, 0),
            primary: false,
        };
        assert_eq!(render.region(Transform::Normal), group.rect(1, 0));
    }

    pub(crate) fn pair(origin: &Output, right: &Output) -> TileGroup {
        group(&[
            (1, origin.clone(), info((0, 0), (2, 1))),
            (2, right.clone(), info((1, 0), (2, 1))),
        ])
        .unwrap()
    }

    #[test]
    fn test_tile_render_info() {
        let (origin, right, other) = (output("DP-1"), output("DP-2"), output("eDP-1"));
        assert!(TileRenderInfo::for_output(&origin).is_none());

        let group = pair(&origin, &right);
        set_tile_state(&origin, TileState::Group(group.clone()));
        set_tile_state(
            &right,
            TileState::Member {
                primary: origin.downgrade(),
                h_loc: 1,
                v_loc: 0,
            },
        );

        let primary = TileRenderInfo::for_output(&origin).unwrap();
        assert!(primary.primary);
        assert_eq!(primary.output, origin);
        assert_eq!(primary.panel, group.size());
        assert_eq!(primary.rect, group.rect(0, 0));

        let member = TileRenderInfo::for_output(&right).unwrap();
        assert!(!member.primary);
        assert_eq!(member.output, origin);
        assert_eq!(member.panel, group.size());
        assert_eq!(member.rect, group.rect(1, 0));

        assert_eq!(tile_group(&origin), Some(group));
        assert_eq!(tile_group(&right), None);
        assert_eq!(tile_primary(&right), Some(origin.clone()));
        assert_eq!(tile_primary(&origin), None);
        assert!(TileRenderInfo::for_output(&other).is_none());

        // A tile of a dissolved group stands on its own again.
        set_tile_state(&right, TileState::None);
        assert_eq!(tile_state(&right), TileState::None);
        assert!(TileRenderInfo::for_output(&right).is_none());
    }

    #[test]
    fn group_does_not_keep_unplugged_outputs_alive() {
        let origin = output("DP-1");
        let right = output("DP-2");
        set_tile_state(&origin, TileState::Group(pair(&origin, &right)));
        let weak = origin.downgrade();
        drop(origin);
        assert!(!weak.is_alive());
    }

    #[test]
    fn reject_repeated_connector_and_overflow() {
        let origin = output("DP-1");
        let right = output("DP-2");
        let mut a = info((0, 0), (2, 1));
        let mut b = info((1, 0), (2, 1));
        assert!(group(&[(1, origin.clone(), a), (1, origin.clone(), b)]).is_none());
        a.size.w = i32::MAX;
        b.size.w = i32::MAX;
        assert!(group(&[(1, origin, a), (2, right, b)]).is_none());
    }

    #[test]
    fn cursor_and_window_cross_the_seam() {
        use smithay::backend::renderer::{
            damage::OutputDamageTracker,
            element::{
                Element, Kind,
                solid::{SolidColorBuffer, SolidColorRenderElement},
            },
        };
        let panel = (5120, 2160);
        let tile = (2560, 2160);
        let scale = 1.5;
        let mut full = OutputDamageTracker::new(panel, scale, Transform::Normal);
        let mut left = OutputDamageTracker::new(tile, scale, Transform::Normal);
        let mut right = OutputDamageTracker::new(tile, scale, Transform::Normal);
        let buffer = SolidColorBuffer::new((32, 32), [1.; 4]);
        for kind in [Kind::Cursor, Kind::ScanoutCandidate] {
            for (x, left_width) in [(2400, 48), (2540, 20), (2560, 0), (2800, 0)] {
                let elem = SolidColorRenderElement::from_buffer(&buffer, (x, 0), scale, 1., kind);
                let scene = [&elem];
                let (_, states) = full.damage_output(1, &scene).unwrap();
                assert_eq!(states.states[elem.id()].visible_area, 48 * 48);
                for (tracker, start, width) in [
                    (&mut left, 0, left_width),
                    (&mut right, 2560, 48 - left_width),
                ] {
                    let local = super::relocate(&elem, (start, 0).into());
                    assert_eq!(local.kind(), kind);
                    assert_eq!(local.id(), elem.id());
                    assert_eq!(local.geometry(scale.into()).loc.x, x - start);
                    let (_, states) = tracker.damage_output(1, &[local]).unwrap();
                    assert_eq!(
                        states
                            .states
                            .get(elem.id())
                            .map_or(0, |state| state.visible_area),
                        width * 48
                    );
                }
            }
        }
    }

    // Exercise Smithay clipping and rendering without requiring a DRM device.
    #[test]
    fn stitched_tiles_match_single_framebuffer() {
        use smithay::backend::{
            allocator::Fourcc,
            renderer::{
                Bind, ExportMem, Offscreen,
                damage::OutputDamageTracker,
                element::{
                    Kind, RenderElement,
                    solid::{SolidColorBuffer, SolidColorRenderElement},
                },
                pixman::PixmanRenderer,
            },
        };

        fn draw(
            size: Size<i32, Physical>,
            transform: Transform,
            elements: &[impl RenderElement<PixmanRenderer>],
        ) -> Vec<u8> {
            let mut renderer = PixmanRenderer::new().unwrap();
            let buffer = size.to_logical(1).to_buffer(1, Transform::Normal);
            let format = Fourcc::Argb8888;
            let mut image = renderer.create_buffer(format, buffer).unwrap();
            let mut fb = renderer.bind(&mut image).unwrap();
            OutputDamageTracker::new(size, 1.5, transform)
                .render_output(&mut renderer, &mut fb, 0, elements, [0., 0., 0., 1.])
                .unwrap();
            let mapping = renderer
                .copy_framebuffer(&fb, Rectangle::from_size(buffer), format)
                .unwrap();
            renderer.map_texture(&mapping).unwrap().to_vec()
        }

        let panel = (24, 16).into();
        let tile = (12, 16).into();
        let scene = [
            SolidColorRenderElement::from_buffer(
                &SolidColorBuffer::new((4, 4), [0., 1., 0., 1.]),
                (7, 6),
                1.5,
                1.,
                Kind::Cursor,
            ),
            SolidColorRenderElement::from_buffer(
                &SolidColorBuffer::new((10, 11), [1., 0., 0., 1.]),
                (3, 5),
                1.5,
                1.,
                Kind::ScanoutCandidate,
            ),
        ];
        for transform in [
            Transform::Normal,
            Transform::_90,
            Transform::_180,
            Transform::_270,
            Transform::Flipped,
            Transform::Flipped90,
            Transform::Flipped180,
            Transform::Flipped270,
        ] {
            let full = draw(panel, transform, &scene);
            let halves = [0, 12].map(|x| {
                let info = TileRenderInfo {
                    output: output("panel"),
                    panel,
                    rect: Rectangle::new((x, 0).into(), tile),
                    primary: x == 0,
                };
                let local = scene
                    .each_ref()
                    .map(|elem| super::relocate(elem, info.region(transform).loc));
                draw(tile, transform, &local)
            });
            for (row, full_row) in full.chunks_exact(24 * 4).enumerate() {
                let start = row * 12 * 4;
                for (expected, half) in full_row.chunks_exact(12 * 4).zip(&halves) {
                    assert_eq!(
                        expected,
                        &half[start..start + 12 * 4],
                        "{transform:?}, row {row}"
                    );
                }
            }
        }
    }

    #[test]
    fn panel_config_survives_partial_hotplug() {
        let origin = output("DP-1");
        let tile = Mode {
            size: (2560, 2160).into(),
            refresh: 59_978,
        };
        origin.add_mode(tile);
        origin.set_preferred(tile);
        let saved = OutputConfig {
            mode: ((5120, 2160), Some(59_978)),
            scale: 1.75,
            position: (1920, 0),
            transform: TransformDef::_90,
            ..Default::default()
        };
        let mut current = saved.clone();
        assert!(!use_available_tile_mode(&origin, &mut current));
        set_tile_state(&origin, TileState::Incomplete);
        assert!(use_available_tile_mode(&origin, &mut current));
        assert_eq!(
            current,
            OutputConfig {
                mode: ((2560, 2160), Some(59_978)),
                ..saved.clone()
            }
        );
        assert!(!use_available_tile_mode(&origin, &mut current));
        let right = output("DP-2");
        let group = pair(&origin, &right);
        set_tile_state(&origin, TileState::Group(group.clone()));
        set_combined_modes(
            &origin,
            &[Mode {
                size: group.size(),
                refresh: tile.refresh,
            }],
        );
        without_tile_mode(&origin, &group, &mut current);
        assert_eq!(current, saved);
    }

    #[test]
    fn test_tile_configs() {
        let origin = output("DP-1");
        let right = output("DP-2");
        let group = pair(&origin, &right);
        // The preferred combined mode comes first.
        let combined = [
            Mode {
                size: (5120, 2160).into(),
                refresh: 40_000,
            },
            Mode {
                size: (5120, 2160).into(),
                refresh: 30_000,
            },
        ];
        set_combined_modes(&origin, &combined);

        // A tile that is not shown to clients is driven like the output standing for
        // the panel, with the mode of its connector and its own color depth.
        let primary = OutputConfig {
            mode: ((5120, 2160), Some(40_000)),
            vrr: AdaptiveSync::Force,
            scale: 2.,
            transform: TransformDef::_90,
            position: (2560, 100),
            enabled: OutputState::Enabled,
            max_bpc: Some(16),
            xwayland_primary: true,
        };
        let mut member = OutputConfig {
            max_bpc: Some(8),
            ..Default::default()
        };
        derive_member_config(&group, &mut member, &primary);
        assert_eq!(
            member,
            OutputConfig {
                mode: ((2560, 2160), Some(40_000)),
                vrr: AdaptiveSync::Force,
                scale: 2.,
                transform: TransformDef::_90,
                position: (2560, 100),
                enabled: OutputState::Enabled,
                max_bpc: Some(8),
                xwayland_primary: false,
            }
        );

        // A disabled panel has no tiles that are driven.
        derive_member_config(
            &group,
            &mut member,
            &OutputConfig {
                enabled: OutputState::Disabled,
                ..primary
            },
        );
        assert_eq!(member.enabled, OutputState::Disabled);

        // A configuration that was saved while the tiles were separate outputs.
        let mut config = OutputConfig {
            mode: ((2560, 2160), Some(40_000)),
            ..Default::default()
        };
        without_tile_mode(&origin, &group, &mut config);
        assert_eq!(config.mode, ((5120, 2160), Some(40_000)));

        // A refresh rate the panel doesn't have falls back to the preferred mode.
        let mut config = OutputConfig {
            mode: ((2560, 2160), Some(60_000)),
            ..Default::default()
        };
        without_tile_mode(&origin, &group, &mut config);
        assert_eq!(config.mode, ((5120, 2160), Some(40_000)));

        // A combined mode is left alone.
        let config = OutputConfig {
            mode: ((5120, 2160), Some(30_000)),
            scale: 1.5,
            ..Default::default()
        };
        let mut replaced = config.clone();
        without_tile_mode(&origin, &group, &mut replaced);
        assert_eq!(replaced, config);
    }
}
