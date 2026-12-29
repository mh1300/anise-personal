/*
 * ANISE Toolkit
 * Copyright (C) 2021-onward Christopher Rabotin <christopher.rabotin@gmail.com> et al. (cf. AUTHORS.md)
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Documentation: https://nyxspace.com/
 */

//! Self-contained HTML/SVG/JS visualizations for [`Almanac`].
//!
//! Designed to render cleanly both inside Jupyter notebook cells (via `Almanac._repr_html_()`
//! and `anise.viz`) and as standalone browser reports (via `anise-cli inspect --html`).
//!
//! No external CDNs or network assets are required. All CSS classes are scoped under
//! `.anise-viz` so embedded notebook output never leaks styles into JupyterLab / VS Code.

use core::fmt::Write;
use std::collections::{BTreeMap, BTreeSet};

use hifitime::{Epoch, TimeScale, Unit};

use crate::{
    NaifId,
    constants::{
        celestial_objects::celestial_name_from_id, orientations::orientation_name_from_id,
    },
    errors::{AlmanacError, AlmanacResult},
    naif::daf::{DafDataType, NAIFSummaryRecord},
    prelude::{Aberration, Frame},
};

use super::Almanac;

// ---------- Escaping & formatting helpers ----------

fn esc_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn esc_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fmt_bytes(bytes: usize) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.2} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn fmt_duration_compact(start: Epoch, end: Epoch) -> String {
    let secs = (end - start).to_seconds().abs();
    let days = secs / 86_400.0;
    if days >= 365.25 {
        format!("{:.0}d ({:.1}y)", days, days / 365.25)
    } else if days >= 1.0 {
        format!("{:.1}d", days)
    } else if secs >= 3600.0 {
        format!("{:.1}h", secs / 3600.0)
    } else {
        format!("{}", (end - start).round(Unit::Second * 1))
    }
}

fn fmt_epoch_short(epoch: Epoch, ts: TimeScale) -> String {
    let s = epoch.to_gregorian_str(ts);
    // Keep YYYY-MM-DD HH:MM:SS for compact tables
    if let Some(idx) = s.find('.') {
        format!("{} {ts}", s[..idx].replace('T', " "))
    } else {
        s.replace('T', " ")
    }
}

fn body_label(id: NaifId) -> String {
    match celestial_name_from_id(id) {
        Some(name) => format!("{name} ({id})"),
        None => format!("{id}"),
    }
}

fn orient_label(id: NaifId) -> String {
    match orientation_name_from_id(id) {
        Some(name) => format!("{name} ({id})"),
        None => format!("{id}"),
    }
}

fn daf_type_label(dt: Option<DafDataType>) -> String {
    match dt {
        Some(DafDataType::Type1ModifiedDifferenceArray) => "Type 1 ModDiff".to_string(),
        Some(DafDataType::Type2ChebyshevTriplet) => "Type 2 Chebyshev".to_string(),
        Some(DafDataType::Type3ChebyshevSextuplet) => "Type 3 Chebyshev".to_string(),
        Some(DafDataType::Type8LagrangeEqualStep) => "Type 8 Lagrange".to_string(),
        Some(DafDataType::Type9LagrangeUnequalStep) => "Type 9 Lagrange".to_string(),
        Some(DafDataType::Type12HermiteEqualStep) => "Type 12 Hermite".to_string(),
        Some(DafDataType::Type13HermiteUnequalStep) => "Type 13 Hermite".to_string(),
        Some(DafDataType::Type21ExtendedModifiedDifferenceArray) => "Type 21 ModDiff".to_string(),
        Some(other) => format!("{other:?}"),
        None => "Unknown".to_string(),
    }
}

fn js_num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".to_string()
    }
}

// ---------- Interval math for coverage & gap detection ----------

#[derive(Clone, Debug)]
struct SegmentRow {
    kind: &'static str, // "SPK" | "BPC"
    kernel: String,
    id: NaifId,
    label: String,
    name: String,
    center_or_parent: NaifId,
    center_or_parent_label: String,
    frame_label: String,
    start: Epoch,
    end: Epoch,
    data_type: String,
    start_idx: i32,
    end_idx: i32,
}

#[derive(Clone, Debug)]
struct GapInfo {
    kind: &'static str,
    id: NaifId,
    label: String,
    start: Epoch,
    end: Epoch,
    prev_kernel: String,
    next_kernel: String,
}

fn merge_intervals(mut intervals: Vec<(Epoch, Epoch)>) -> Vec<(Epoch, Epoch)> {
    if intervals.is_empty() {
        return intervals;
    }
    intervals.sort_by_key(|(s, e)| (*s, *e));
    let mut merged: Vec<(Epoch, Epoch)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut() {
            // Treat touching / within 1s intervals as continuous
            if s <= last.1 + Unit::Second * 1.0 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

fn intersect_interval_sets(a: &[(Epoch, Epoch)], b: &[(Epoch, Epoch)]) -> Vec<(Epoch, Epoch)> {
    let mut out = Vec::new();
    for &(as_, ae) in a {
        for &(bs, be) in b {
            let s = if as_ > bs { as_ } else { bs };
            let e = if ae < be { ae } else { be };
            if s < e {
                out.push((s, e));
            }
        }
    }
    merge_intervals(out)
}

#[derive(Clone, Debug)]
struct CoverageSummary {
    segments: Vec<SegmentRow>,
    gaps: Vec<GapInfo>,
    total_span: Option<(Epoch, Epoch)>,
    common_overlaps: Vec<(Epoch, Epoch)>,
}

fn compute_coverage(almanac: &Almanac) -> CoverageSummary {
    let mut segments = Vec::new();

    for (alias, spk) in &almanac.spk_data {
        let summary_size = spk.file_record().map(|fr| fr.summary_size()).unwrap_or(0);
        let mut idx = None;
        loop {
            let Ok(summaries) = spk.data_summaries(idx) else {
                break;
            };
            let name_rcrd = spk.name_record(idx).ok();
            for (sno, s) in summaries.iter().enumerate() {
                if s.is_empty() {
                    continue;
                }
                let name = name_rcrd
                    .as_ref()
                    .map(|r| r.nth_name(sno, summary_size).trim().to_string())
                    .filter(|n| !n.is_empty())
                    .unwrap_or_else(|| "—".to_string());
                segments.push(SegmentRow {
                    kind: "SPK",
                    kernel: alias.clone(),
                    id: s.target_id,
                    label: body_label(s.target_id),
                    name,
                    center_or_parent: s.center_id,
                    center_or_parent_label: body_label(s.center_id),
                    frame_label: orient_label(s.frame_id),
                    start: s.start_epoch(),
                    end: s.end_epoch(),
                    data_type: daf_type_label(s.data_type().ok()),
                    start_idx: s.start_idx,
                    end_idx: s.end_idx,
                });
            }
            match spk.daf_summary(idx) {
                Ok(daf_sum) if !daf_sum.is_final_record() => idx = Some(daf_sum.next_record()),
                _ => break,
            }
        }
    }

    for (alias, bpc) in &almanac.bpc_data {
        let summary_size = bpc.file_record().map(|fr| fr.summary_size()).unwrap_or(0);
        let mut idx = None;
        loop {
            let Ok(summaries) = bpc.data_summaries(idx) else {
                break;
            };
            let name_rcrd = bpc.name_record(idx).ok();
            for (sno, s) in summaries.iter().enumerate() {
                if s.is_empty() {
                    continue;
                }
                let name = name_rcrd
                    .as_ref()
                    .map(|r| r.nth_name(sno, summary_size).trim().to_string())
                    .filter(|n| !n.is_empty())
                    .unwrap_or_else(|| "—".to_string());
                segments.push(SegmentRow {
                    kind: "BPC",
                    kernel: alias.clone(),
                    id: s.frame_id,
                    label: orient_label(s.frame_id),
                    name,
                    center_or_parent: s.inertial_frame_id,
                    center_or_parent_label: orient_label(s.inertial_frame_id),
                    frame_label: orient_label(s.inertial_frame_id),
                    start: s.start_epoch(),
                    end: s.end_epoch(),
                    data_type: daf_type_label(s.data_type().ok()),
                    start_idx: s.start_idx,
                    end_idx: s.end_idx,
                });
            }
            match bpc.daf_summary(idx) {
                Ok(daf_sum) if !daf_sum.is_final_record() => idx = Some(daf_sum.next_record()),
                _ => break,
            }
        }
    }

    let total_span = if segments.is_empty() {
        None
    } else {
        let min_s = segments.iter().map(|s| s.start).min().unwrap();
        let max_e = segments.iter().map(|s| s.end).max().unwrap();
        Some((min_s, max_e))
    };

    // Group by (kind, id) to detect gaps and compute common overlap across all entities
    let mut by_entity: BTreeMap<(&'static str, NaifId), Vec<&SegmentRow>> = BTreeMap::new();
    for seg in &segments {
        by_entity.entry((seg.kind, seg.id)).or_default().push(seg);
    }

    let mut gaps = Vec::new();
    let mut common_overlaps: Option<Vec<(Epoch, Epoch)>> = None;

    for (&(kind, id), list) in &by_entity {
        let mut sorted = list.clone();
        sorted.sort_by_key(|s| (s.start, s.end));
        let mut cur_end = sorted[0].end;
        let mut cur_kernel = sorted[0].kernel.clone();
        for seg in sorted.iter().skip(1) {
            if seg.start > cur_end + Unit::Second * 1.0 {
                gaps.push(GapInfo {
                    kind,
                    id,
                    label: seg.label.clone(),
                    start: cur_end,
                    end: seg.start,
                    prev_kernel: cur_kernel.clone(),
                    next_kernel: seg.kernel.clone(),
                });
            }
            if seg.end > cur_end {
                cur_end = seg.end;
                cur_kernel = seg.kernel.clone();
            }
        }

        let merged = merge_intervals(sorted.iter().map(|s| (s.start, s.end)).collect());
        common_overlaps = Some(match common_overlaps {
            None => merged,
            Some(prev) => intersect_interval_sets(&prev, &merged),
        });
    }

    gaps.sort_by_key(|g| g.start);

    CoverageSummary {
        segments,
        gaps,
        total_span,
        common_overlaps: common_overlaps.unwrap_or_default(),
    }
}

// ---------- Shared scoped CSS ----------

const SCOPED_CSS: &str = r#"
.anise-viz {
  --av-bg: #111317;
  --av-card: #181b21;
  --av-card-2: #1f232b;
  --av-border: #2c313c;
  --av-fg: #e6e9ef;
  --av-muted: #949ca8;
  --av-code: #c7d2fe;
  --av-spk: #3b82f6;
  --av-bpc: #8b5cf6;
  --av-pca: #10b981;
  --av-sca: #f59e0b;
  --av-epa: #ec4899;
  --av-lda: #14b8a6;
  --av-ok: #22c55e;
  --av-err: #ef4444;
  --av-warn: #f59e0b;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
  font-size: 13px;
  line-height: 1.45;
  color: var(--av-fg);
  background: var(--av-bg);
  border: 1px solid var(--av-border);
  border-radius: 10px;
  padding: 16px;
  box-sizing: border-box;
  max-width: 100%;
  overflow-x: auto;
}
@media (prefers-color-scheme: light) {
  .anise-viz {
    --av-bg: #f8f9fb;
    --av-card: #ffffff;
    --av-card-2: #f1f3f6;
    --av-border: #d8dde6;
    --av-fg: #181b21;
    --av-muted: #5a6473;
    --av-code: #3730a3;
  }
}
.anise-viz * { box-sizing: border-box; }
.anise-viz code, .anise-viz .av-mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-variant-numeric: tabular-nums;
}
.anise-viz code { color: var(--av-code); font-size: 12px; }
.av-header {
  display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
  gap: 8px; padding-bottom: 10px; margin-bottom: 12px; border-bottom: 1px solid var(--av-border);
}
.av-title { font-size: 15px; font-weight: 700; letter-spacing: 0.02em; margin: 0; }
.av-sub { font-size: 12px; color: var(--av-muted); }
.av-kpis {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
  gap: 8px; margin-bottom: 14px;
}
.av-kpi {
  background: var(--av-card); border: 1px solid var(--av-border);
  border-radius: 8px; padding: 10px 12px; min-width: 0;
}
.av-kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--av-muted); font-weight: 600; }
.av-kpi-val { font-size: 13px; font-weight: 600; margin-top: 3px; word-break: break-word; }
.av-kpi-note { font-size: 11px; color: var(--av-muted); margin-top: 2px; }
.av-section {
  background: var(--av-card); border: 1px solid var(--av-border);
  border-radius: 8px; margin-bottom: 8px; overflow: hidden;
}
.av-section > summary {
  list-style: none; cursor: pointer; padding: 9px 12px;
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  background: var(--av-card-2); font-weight: 600; font-size: 12.5px; user-select: none;
}
.av-section > summary::-webkit-details-marker { display: none; }
.av-section > summary::before { content: "▸ "; color: var(--av-muted); font-size: 11px; margin-right: 4px; }
.av-section[open] > summary::before { content: "▾ "; }
.av-section-body { padding: 10px 12px; border-top: 1px solid var(--av-border); }
.av-badge {
  display: inline-block; padding: 2px 7px; border-radius: 999px;
  font-size: 11px; font-weight: 600; color: #fff; white-space: nowrap;
}
.av-kernel {
  border: 1px solid var(--av-border); border-radius: 7px; margin-bottom: 8px; overflow: hidden;
  background: var(--av-bg);
}
.av-kernel:last-child { margin-bottom: 0; }
.av-kernel > summary {
  cursor: pointer; padding: 7px 10px; font-size: 12px; font-weight: 600;
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px;
}
.av-kernel-body { padding: 8px 10px; border-top: 1px solid var(--av-border); overflow-x: auto; }
.av-meta-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 6px; margin-bottom: 8px;
}
.av-meta-cell {
  background: var(--av-card); border: 1px solid var(--av-border);
  border-radius: 5px; padding: 5px 8px; font-size: 11.5px;
}
.av-meta-cell span { display: block; font-size: 10.5px; color: var(--av-muted); }
.av-comments {
  background: var(--av-card); border: 1px solid var(--av-border); border-radius: 5px;
  padding: 6px 8px; margin-bottom: 8px; font-size: 11.5px;
}
.av-comments pre {
  margin: 6px 0 0; max-height: 180px; overflow: auto; white-space: pre-wrap;
  color: var(--av-muted); font-size: 11px;
}
.anise-viz table { width: 100%; border-collapse: collapse; font-size: 11.5px; min-width: 520px; }
.anise-viz th {
  text-align: left; padding: 5px 8px; font-size: 11px; text-transform: uppercase;
  letter-spacing: 0.04em; color: var(--av-muted); border-bottom: 1px solid var(--av-border);
  white-space: nowrap;
}
.anise-viz td {
  padding: 5px 8px; border-bottom: 1px solid var(--av-border); vertical-align: top;
  white-space: nowrap;
}
.anise-viz tr:last-child td { border-bottom: none; }
.av-pill-ok { background: rgba(34,197,94,0.16); color: var(--av-ok); padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }
.av-pill-warn { background: rgba(245,158,11,0.16); color: var(--av-warn); padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }
.av-pill-err { background: rgba(239,68,68,0.16); color: var(--av-err); padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }
.av-empty { color: var(--av-muted); font-size: 12px; font-style: italic; padding: 4px 0; }
.av-grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 10px; }
.av-grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 10px; }
.av-panel {
  background: var(--av-card); border: 1px solid var(--av-border);
  border-radius: 8px; padding: 12px; min-width: 0;
}
.av-panel-title { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--av-muted); margin-bottom: 8px; }
.av-gantt-wrap { overflow-x: auto; }
.av-gantt-row { display: grid; grid-template-columns: 200px 1fr; gap: 10px; align-items: center; padding: 3px 0; min-width: 580px; }
.av-gantt-label { font-size: 11.5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.av-gantt-track {
  position: relative; height: 22px; background: var(--av-bg);
  border: 1px solid var(--av-border); border-radius: 4px; overflow: hidden;
}
.av-gantt-bar {
  position: absolute; top: 3px; bottom: 3px; border-radius: 3px; border: none;
  cursor: pointer; padding: 0 5px; font-size: 10.5px; font-weight: 600; color: #fff;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; line-height: 16px;
}
.av-gantt-bar:hover { filter: brightness(1.12); }
.av-gantt-gap {
  position: absolute; top: 2px; bottom: 2px; border-radius: 3px;
  border: 1px dashed var(--av-err);
  background: repeating-linear-gradient(45deg, rgba(239,68,68,0.22), rgba(239,68,68,0.22) 4px, transparent 4px, transparent 8px);
}
.av-gantt-overlap {
  position: absolute; top: 0; bottom: 0; pointer-events: none;
  background: rgba(34,197,94,0.11);
  border-left: 1px dashed var(--av-ok); border-right: 1px dashed var(--av-ok);
}
.av-gantt-info {
  margin-top: 8px; padding: 7px 10px; background: var(--av-bg);
  border: 1px solid var(--av-border); border-radius: 6px; font-size: 12px; color: var(--av-muted);
}
.av-tree ul { list-style: none; padding-left: 18px; margin: 4px 0; border-left: 1px solid var(--av-border); }
.av-tree > ul { padding-left: 0; border-left: none; }
.av-tree-node {
  display: inline-flex; align-items: center; gap: 6px; padding: 3px 7px; margin: 2px 0;
  border-radius: 5px; border: 1px solid transparent; cursor: pointer; font-size: 12px;
  background: transparent; color: var(--av-fg); text-align: left;
}
.av-tree-node:hover { background: var(--av-card-2); }
.av-tree-node.active {
  background: rgba(59,130,246,0.18); border-color: var(--av-spk); font-weight: 600;
}
.av-tree-node.active-orient {
  background: rgba(139,92,246,0.18); border-color: var(--av-bpc); font-weight: 600;
}
.av-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
.av-ctrl-bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  background: var(--av-card); border: 1px solid var(--av-border);
  border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; font-size: 12px;
}
.av-ctrl-bar input[type="range"] { flex: 1; min-width: 140px; accent-color: var(--av-spk); }
.av-btn {
  padding: 4px 10px; border-radius: 6px; border: 1px solid var(--av-border);
  background: var(--av-card-2); color: var(--av-fg); font-size: 12px; cursor: pointer;
}
.av-btn:hover { border-color: var(--av-spk); }
.av-canvas { width: 100%; height: 270px; display: block; border-radius: 6px; border: 1px solid var(--av-border); background: var(--av-bg); cursor: grab; touch-action: none; }
"#;

// ---------- Public Almanac visualization methods ----------

impl Almanac {
    /// Renders a self-contained HTML inspector card for this `Almanac`, suitable for
    /// Jupyter `_repr_html_()` output and browser inspection.
    pub fn to_html(&self) -> String {
        let cov = compute_coverage(self);
        let total_kernels = self.spk_data.len()
            + self.bpc_data.len()
            + self.planetary_data.len()
            + self.spacecraft_data.len()
            + self.euler_param_data.len()
            + self.location_data.len();

        let total_bytes: usize = self.spk_data.values().map(|s| s.bytes.len()).sum::<usize>()
            + self.bpc_data.values().map(|b| b.bytes.len()).sum::<usize>();

        let mut kind_list = Vec::new();
        if !self.spk_data.is_empty() {
            kind_list.push("SPK");
        }
        if !self.bpc_data.is_empty() {
            kind_list.push("BPC");
        }
        if !self.planetary_data.is_empty() {
            kind_list.push("PCA");
        }
        if !self.spacecraft_data.is_empty() {
            kind_list.push("SCA");
        }
        if !self.euler_param_data.is_empty() {
            kind_list.push("EPA");
        }
        if !self.location_data.is_empty() {
            kind_list.push("LDA");
        }
        let kinds_summary = if kind_list.is_empty() {
            "Empty".to_string()
        } else {
            kind_list.join(" · ")
        };

        let overlap_html = match cov.common_overlaps.as_slice() {
            [] => "No common time overlap".to_string(),
            [(s, e)] => format!(
                "{} → {}",
                fmt_epoch_short(*s, TimeScale::TDB),
                fmt_epoch_short(*e, TimeScale::TDB)
            ),
            many => format!(
                "{} windows ({} → …)",
                many.len(),
                fmt_epoch_short(many[0].0, TimeScale::TDB)
            ),
        };

        let status_html = if total_kernels == 0 {
            r#"<span class="av-pill-warn">Empty Almanac</span>"#.to_string()
        } else if cov.gaps.is_empty() {
            r#"<span class="av-pill-ok">Ready</span> No coverage gaps"#.to_string()
        } else {
            format!(
                r#"<span class="av-pill-warn">{} gap(s) detected</span>"#,
                cov.gaps.len()
            )
        };

        let mut h = String::with_capacity(16 * 1024);
        let _ = write!(
            h,
            r#"<div class="anise-viz"><style>{SCOPED_CSS}</style>
<div class="av-header">
  <h2 class="av-title">ANISE ALMANAC INSPECTOR <span class="av-sub">v{}</span></h2>
  <span class="av-sub">Rust Engine &middot; Precomputed Kernel Evaluation (No Propagation)</span>
</div>
<div class="av-kpis">
  <div class="av-kpi">
    <div class="av-kpi-label">Loaded Kernels</div>
    <div class="av-kpi-val av-mono">{total_kernels} kernel(s)</div>
    <div class="av-kpi-note">{kinds_summary}</div>
  </div>
  <div class="av-kpi">
    <div class="av-kpi-label">Time Scales Supported</div>
    <div class="av-kpi-val av-mono">UTC &middot; TDB &middot; ET &middot; TAI &middot; TT</div>
    <div class="av-kpi-note">hifitime nanosecond Epoch</div>
  </div>
  <div class="av-kpi">
    <div class="av-kpi-label">Common Valid Overlap</div>
    <div class="av-kpi-val av-mono">{overlap_html}</div>
    <div class="av-kpi-note">{} total segment(s)</div>
  </div>
  <div class="av-kpi">
    <div class="av-kpi-label">Status</div>
    <div class="av-kpi-val">{status_html}</div>
    <div class="av-kpi-note">{}</div>
  </div>
  <div class="av-kpi">
    <div class="av-kpi-label">DAF Memory Footprint</div>
    <div class="av-kpi-val av-mono">{}</div>
    <div class="av-kpi-note">SPK + BPC raw buffers</div>
  </div>
</div>"#,
            env!("CARGO_PKG_VERSION"),
            cov.segments.len(),
            if cov.gaps.is_empty() {
                "All entity timelines continuous"
            } else {
                "Outside bounds returns NoInterpolationData"
            },
            fmt_bytes(total_bytes),
        );

        // --- SPK Section ---
        let _ = write!(
            h,
            r#"<details class="av-section"{}>
<summary><span>SPK (Ephemeris / Translation &mdash; Position &amp; Velocity Only, No Attitude)</span>
<span><span class="av-sub">{} file(s) </span><span class="av-badge" style="background:var(--av-spk)">SPK</span></span></summary>
<div class="av-section-body">"#,
            if !self.spk_data.is_empty() {
                " open"
            } else {
                ""
            },
            self.spk_data.len()
        );
        if self.spk_data.is_empty() {
            h.push_str(r#"<div class="av-empty">No SPK kernels loaded.</div>"#);
        } else {
            for (alias, spk) in &self.spk_data {
                let fr = spk.file_record().ok();
                let internal = fr
                    .as_ref()
                    .and_then(|r| r.internal_filename().ok())
                    .unwrap_or("—");
                let endian = fr
                    .as_ref()
                    .and_then(|r| r.endianness().ok())
                    .map(|e| format!("{e:?}"))
                    .unwrap_or_else(|| "Unknown".to_string());
                let fwd = fr.as_ref().map(|r| r.forward).unwrap_or(0);
                let free_addr = fr.as_ref().map(|r| r.free_addr).unwrap_or(0);
                let crc = spk.crc32();
                let _ = write!(
                    h,
                    r#"<details class="av-kernel" open><summary><span><code>{}</code></span><span class="av-sub av-mono">{} &middot; CRC32 {crc}</span></summary><div class="av-kernel-body">
<div class="av-meta-grid">
  <div class="av-meta-cell"><span>FileRecord internal_filename</span><strong class="av-mono">{}</strong></div>
  <div class="av-meta-cell"><span>Endianness</span><strong class="av-mono">{endian}</strong></div>
  <div class="av-meta-cell"><span>Forward pointer (Rec #)</span><strong class="av-mono">{fwd}</strong></div>
  <div class="av-meta-cell"><span>Free word addr</span><strong class="av-mono">{free_addr}</strong></div>
</div>"#,
                    esc_html(alias),
                    fmt_bytes(spk.bytes.len()),
                    esc_html(internal),
                );
                if let Ok(Some(comments)) = spk.comments()
                    && !comments.trim().is_empty()
                {
                    let _ = write!(
                        h,
                        r#"<details class="av-comments"><summary>Embedded DAF comments()</summary><pre>{}</pre></details>"#,
                        esc_html(comments.trim())
                    );
                }
                h.push_str(
                    r#"<table><thead><tr><th>Target</th><th>Name</th><th>Center</th><th>Start (TDB)</th><th>End (TDB)</th><th>Duration</th><th>Frame (vectors)</th><th>Type</th><th>DAF Words</th></tr></thead><tbody>"#,
                );
                for seg in cov
                    .segments
                    .iter()
                    .filter(|s| s.kind == "SPK" && &s.kernel == alias)
                {
                    let _ = write!(
                        h,
                        r#"<tr><td>{}</td><td class="av-mono">{}</td><td>{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td>{}</td><td class="av-mono">{}</td><td class="av-mono">{}..{}</td></tr>"#,
                        esc_html(&seg.label),
                        esc_html(&seg.name),
                        esc_html(&seg.center_or_parent_label),
                        fmt_epoch_short(seg.start, TimeScale::TDB),
                        fmt_epoch_short(seg.end, TimeScale::TDB),
                        fmt_duration_compact(seg.start, seg.end),
                        esc_html(&seg.frame_label),
                        esc_html(&seg.data_type),
                        seg.start_idx,
                        seg.end_idx,
                    );
                }
                h.push_str("</tbody></table></div></details>");
            }
        }
        h.push_str("</div></details>");

        // --- BPC Section ---
        let _ = write!(
            h,
            r#"<details class="av-section"{}>
<summary><span>BPC (Body Orientation / Rotation Over Time)</span>
<span><span class="av-sub">{} file(s) </span><span class="av-badge" style="background:var(--av-bpc)">BPC</span></span></summary>
<div class="av-section-body">"#,
            if self.spk_data.is_empty() && !self.bpc_data.is_empty() {
                " open"
            } else {
                ""
            },
            self.bpc_data.len()
        );
        if self.bpc_data.is_empty() {
            h.push_str(r#"<div class="av-empty">No BPC kernels loaded.</div>"#);
        } else {
            for (alias, bpc) in &self.bpc_data {
                let fr = bpc.file_record().ok();
                let internal = fr
                    .as_ref()
                    .and_then(|r| r.internal_filename().ok())
                    .unwrap_or("—");
                let crc = bpc.crc32();
                let _ = write!(
                    h,
                    r#"<details class="av-kernel" open><summary><span><code>{}</code></span><span class="av-sub av-mono">{} &middot; CRC32 {crc} &middot; {}</span></summary><div class="av-kernel-body">"#,
                    esc_html(alias),
                    fmt_bytes(bpc.bytes.len()),
                    esc_html(internal),
                );
                if let Ok(Some(comments)) = bpc.comments()
                    && !comments.trim().is_empty()
                {
                    let _ = write!(
                        h,
                        r#"<details class="av-comments"><summary>Embedded DAF comments()</summary><pre>{}</pre></details>"#,
                        esc_html(comments.trim())
                    );
                }
                h.push_str(
                    r#"<table><thead><tr><th>Frame</th><th>Segment Name</th><th>Inertial Frame</th><th>Start (TDB)</th><th>End (TDB)</th><th>Duration</th><th>Type</th><th>DAF Words</th></tr></thead><tbody>"#,
                );
                for seg in cov
                    .segments
                    .iter()
                    .filter(|s| s.kind == "BPC" && &s.kernel == alias)
                {
                    let _ = write!(
                        h,
                        r#"<tr><td>{}</td><td class="av-mono">{}</td><td>{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}..{}</td></tr>"#,
                        esc_html(&seg.label),
                        esc_html(&seg.name),
                        esc_html(&seg.center_or_parent_label),
                        fmt_epoch_short(seg.start, TimeScale::TDB),
                        fmt_epoch_short(seg.end, TimeScale::TDB),
                        fmt_duration_compact(seg.start, seg.end),
                        esc_html(&seg.data_type),
                        seg.start_idx,
                        seg.end_idx,
                    );
                }
                h.push_str("</tbody></table></div></details>");
            }
        }
        h.push_str("</div></details>");

        // --- PCA Section ---
        let _ = write!(
            h,
            r#"<details class="av-section">
<summary><span>PCA (Planetary Physical Constants &amp; Triaxial Ellipsoids)</span>
<span><span class="av-sub">{} file(s) </span><span class="av-badge" style="background:var(--av-pca)">PCA</span></span></summary>
<div class="av-section-body">"#,
            self.planetary_data.len()
        );
        if self.planetary_data.is_empty() {
            h.push_str(r#"<div class="av-empty">No PCA datasets loaded.</div>"#);
        } else {
            for (alias, ds) in &self.planetary_data {
                let _ = write!(
                    h,
                    r#"<details class="av-kernel"><summary><span><code>{}</code></span><span class="av-sub av-mono">v{} &middot; {} &middot; checksum {}</span></summary><div class="av-kernel-body">
<div class="av-meta-grid">
  <div class="av-meta-cell"><span>Originator</span><strong>{}</strong></div>
  <div class="av-meta-cell"><span>Creation Date</span><strong class="av-mono">{}</strong></div>
  <div class="av-meta-cell"><span>Entries</span><strong class="av-mono">{}</strong></div>
</div>
<table><thead><tr><th>Name</th><th>ID</th><th>Parent ID</th><th>μ (km³/s²)</th><th>Radii a/b/c (km)</th><th>Pole RA</th><th>Pole Dec</th><th>Prime Meridian</th><th># Nut/Prec</th></tr></thead><tbody>"#,
                    esc_html(alias),
                    ds.metadata.anise_version,
                    fmt_epoch_short(ds.metadata.creation_date, TimeScale::UTC),
                    ds.data_checksum,
                    esc_html(&ds.metadata.originator),
                    fmt_epoch_short(ds.metadata.creation_date, TimeScale::UTC),
                    ds.lut.entries().len(),
                );
                let entries = ds.lut.entries();
                let mut sorted: Vec<_> = entries.values().collect();
                sorted.sort_by_key(|(id, _)| id.unwrap_or(0));
                for (opt_id, opt_name) in sorted {
                    let data = match (opt_id, opt_name) {
                        (Some(id), _) => ds.get_by_id(*id).ok(),
                        (None, Some(n)) => ds.get_by_name(n).ok(),
                        _ => None,
                    };
                    if let Some(p) = data {
                        let radii = p
                            .shape
                            .map(|s| {
                                format!(
                                    "{:.3} / {:.3} / {:.3}",
                                    s.semi_major_equatorial_radius_km,
                                    s.semi_minor_equatorial_radius_km,
                                    s.polar_radius_km
                                )
                            })
                            .unwrap_or_else(|| "Unset".to_string());
                        let ra = p
                            .pole_right_ascension
                            .map(|v| format!("{v}"))
                            .unwrap_or_else(|| "Unset".to_string());
                        let dec = p
                            .pole_declination
                            .map(|v| format!("{v}"))
                            .unwrap_or_else(|| "Unset".to_string());
                        let pm = p
                            .prime_meridian
                            .map(|v| format!("{v}"))
                            .unwrap_or_else(|| "Unset".to_string());
                        let _ = write!(
                            h,
                            r#"<tr><td>{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{:.6}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td></tr>"#,
                            esc_html(opt_name.as_deref().unwrap_or("Unset")),
                            opt_id.map(|i| i.to_string()).unwrap_or_else(|| "Unset".to_string()),
                            p.parent_id,
                            p.mu_km3_s2,
                            esc_html(&radii),
                            esc_html(&ra),
                            esc_html(&dec),
                            esc_html(&pm),
                            p.num_nut_prec_angles,
                        );
                    }
                }
                h.push_str("</tbody></table></div></details>");
            }
        }
        h.push_str("</div></details>");

        // --- SCA Section ---
        let _ = write!(
            h,
            r#"<details class="av-section">
<summary><span>SCA (Spacecraft Properties: Mass, SRP, Drag, Inertia)</span>
<span><span class="av-sub">{} file(s) </span><span class="av-badge" style="background:var(--av-sca)">SCA</span></span></summary>
<div class="av-section-body">"#,
            self.spacecraft_data.len()
        );
        if self.spacecraft_data.is_empty() {
            h.push_str(r#"<div class="av-empty">No SCA datasets loaded.</div>"#);
        } else {
            for (alias, ds) in &self.spacecraft_data {
                let _ = write!(
                    h,
                    r#"<details class="av-kernel"><summary><span><code>{}</code></span><span class="av-sub av-mono">v{} &middot; checksum {}</span></summary><div class="av-kernel-body">
<table><thead><tr><th>Name</th><th>ID</th><th>Mass dry/prop/extra (kg)</th><th>SRP (m², Cr)</th><th>Drag (m², Cd)</th><th>Inertia Ixx/Iyy/Izz (kg·m²)</th></tr></thead><tbody>"#,
                    esc_html(alias),
                    ds.metadata.anise_version,
                    ds.data_checksum,
                );
                let entries = ds.lut.entries();
                let mut sorted: Vec<_> = entries.values().collect();
                sorted.sort_by_key(|(id, _)| id.unwrap_or(0));
                for (opt_id, opt_name) in sorted {
                    let data = match (opt_id, opt_name) {
                        (Some(id), _) => ds.get_by_id(*id).ok(),
                        (None, Some(n)) => ds.get_by_name(n).ok(),
                        _ => None,
                    };
                    if let Some(sc) = data {
                        let mass = sc
                            .mass
                            .map(|m| {
                                format!(
                                    "{:.2} / {:.2} / {:.2}",
                                    m.dry_mass_kg, m.prop_mass_kg, m.extra_mass_kg
                                )
                            })
                            .unwrap_or_else(|| "Unset".to_string());
                        let srp = sc
                            .srp_data
                            .map(|s| format!("{:.3}, {:.3}", s.area_m2, s.coeff_reflectivity))
                            .unwrap_or_else(|| "Unset".to_string());
                        let drag = sc
                            .drag_data
                            .map(|d| format!("{:.3}, {:.3}", d.area_m2, d.coeff_drag))
                            .unwrap_or_else(|| "Unset".to_string());
                        let inertia = sc
                            .inertia
                            .map(|i| {
                                format!(
                                    "{:.2} / {:.2} / {:.2}",
                                    i.i_xx_kgm2, i.i_yy_kgm2, i.i_zz_kgm2
                                )
                            })
                            .unwrap_or_else(|| "Unset".to_string());
                        let _ = write!(
                            h,
                            r#"<tr><td>{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td></tr>"#,
                            esc_html(opt_name.as_deref().unwrap_or("Unset")),
                            opt_id.map(|i| i.to_string()).unwrap_or_else(|| "Unset".to_string()),
                            mass,
                            srp,
                            drag,
                            inertia,
                        );
                    }
                }
                h.push_str("</tbody></table></div></details>");
            }
        }
        h.push_str("</div></details>");

        // --- EPA Section ---
        let _ = write!(
            h,
            r#"<details class="av-section">
<summary><span>EPA (Static Euler Parameter / Quaternion Rotations)</span>
<span><span class="av-sub">{} file(s) </span><span class="av-badge" style="background:var(--av-epa)">EPA</span></span></summary>
<div class="av-section-body">"#,
            self.euler_param_data.len()
        );
        if self.euler_param_data.is_empty() {
            h.push_str(r#"<div class="av-empty">No EPA datasets loaded.</div>"#);
        } else {
            for (alias, ds) in &self.euler_param_data {
                let _ = write!(
                    h,
                    r#"<details class="av-kernel"><summary><span><code>{}</code></span><span class="av-sub av-mono">v{} &middot; checksum {}</span></summary><div class="av-kernel-body">
<table><thead><tr><th>Name</th><th>ID</th><th>From ID</th><th>To ID</th><th>w</th><th>x</th><th>y</th><th>z</th></tr></thead><tbody>"#,
                    esc_html(alias),
                    ds.metadata.anise_version,
                    ds.data_checksum,
                );
                let entries = ds.lut.entries();
                let mut sorted: Vec<_> = entries.values().collect();
                sorted.sort_by_key(|(id, _)| id.unwrap_or(0));
                for (opt_id, opt_name) in sorted {
                    let data = match (opt_id, opt_name) {
                        (Some(id), _) => ds.get_by_id(*id).ok(),
                        (None, Some(n)) => ds.get_by_name(n).ok(),
                        _ => None,
                    };
                    if let Some(q) = data {
                        let _ = write!(
                            h,
                            r#"<tr><td>{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{}</td><td class="av-mono">{:.6}</td><td class="av-mono">{:.6}</td><td class="av-mono">{:.6}</td><td class="av-mono">{:.6}</td></tr>"#,
                            esc_html(opt_name.as_deref().unwrap_or("Unset")),
                            opt_id.map(|i| i.to_string()).unwrap_or_else(|| "Unset".to_string()),
                            q.from,
                            q.to,
                            q.w,
                            q.x,
                            q.y,
                            q.z,
                        );
                    }
                }
                h.push_str("</tbody></table></div></details>");
            }
        }
        h.push_str("</div></details>");

        // --- LDA Section ---
        let _ = write!(
            h,
            r#"<details class="av-section">
<summary><span>LDA (Ground Stations / Topocentric Coordinates &amp; Terrain Masks)</span>
<span><span class="av-sub">{} file(s) </span><span class="av-badge" style="background:var(--av-lda)">LDA</span></span></summary>
<div class="av-section-body">"#,
            self.location_data.len()
        );
        if self.location_data.is_empty() {
            h.push_str(r#"<div class="av-empty">No LDA datasets loaded.</div>"#);
        } else {
            for (alias, ds) in &self.location_data {
                let _ = write!(
                    h,
                    r#"<details class="av-kernel"><summary><span><code>{}</code></span><span class="av-sub av-mono">v{} &middot; checksum {}</span></summary><div class="av-kernel-body">
<table><thead><tr><th>Name</th><th>ID</th><th>Lat (°)</th><th>Lon (°)</th><th>Height (km)</th><th>Frame</th><th>Terrain Mask</th><th>Ignore Mask?</th></tr></thead><tbody>"#,
                    esc_html(alias),
                    ds.metadata.anise_version,
                    ds.data_checksum,
                );
                let entries = ds.lut.entries();
                let mut sorted: Vec<_> = entries.values().collect();
                sorted.sort_by_key(|(id, _)| id.unwrap_or(0));
                for (opt_id, opt_name) in sorted {
                    let data = match (opt_id, opt_name) {
                        (Some(id), _) => ds.get_by_id(*id).ok(),
                        (None, Some(n)) => ds.get_by_name(n).ok(),
                        _ => None,
                    };
                    if let Some(loc) = data {
                        let mask_desc = if loc.terrain_mask.is_empty() {
                            "None".to_string()
                        } else {
                            let min_el = loc
                                .terrain_mask
                                .iter()
                                .map(|m| m.elevation_mask_deg)
                                .fold(f64::INFINITY, f64::min);
                            let max_el = loc
                                .terrain_mask
                                .iter()
                                .map(|m| m.elevation_mask_deg)
                                .fold(f64::NEG_INFINITY, f64::max);
                            format!(
                                "{} pts ({min_el:.1}°–{max_el:.1}°)",
                                loc.terrain_mask.len()
                            )
                        };
                        let _ = write!(
                            h,
                            r#"<tr><td>{}</td><td class="av-mono">{}</td><td class="av-mono">{:.4}</td><td class="av-mono">{:.4}</td><td class="av-mono">{:.3}</td><td>{}</td><td class="av-mono">{}</td><td>{}</td></tr>"#,
                            esc_html(opt_name.as_deref().unwrap_or("Unset")),
                            opt_id.map(|i| i.to_string()).unwrap_or_else(|| "Unset".to_string()),
                            loc.latitude_deg,
                            loc.longitude_deg,
                            loc.height_km,
                            esc_html(&orient_label(loc.frame.orientation_id)),
                            mask_desc,
                            if loc.terrain_mask_ignored { "Yes" } else { "No" },
                        );
                    }
                }
                h.push_str("</tbody></table></div></details>");
            }
        }
        h.push_str("</div></details></div>");
        h
    }

    /// Renders an interactive Coverage Timeline (Gantt) and side-by-side Translation /
    /// Orientation kinematic hierarchy trees as self-contained HTML/JS.
    pub fn coverage_and_hierarchy_html(&self) -> String {
        let cov = compute_coverage(self);
        let uid = format!(
            "av_cov_{:x}",
            (self as *const Almanac as usize) ^ cov.segments.len()
        );

        let span_txt = cov
            .total_span
            .map(|(s, e)| {
                format!(
                    "{} → {} ({})",
                    fmt_epoch_short(s, TimeScale::TDB),
                    fmt_epoch_short(e, TimeScale::TDB),
                    fmt_duration_compact(s, e)
                )
            })
            .unwrap_or_else(|| "No time-bounded SPK/BPC segments loaded".to_string());

        let overlap_txt = match cov.common_overlaps.as_slice() {
            [] => "None".to_string(),
            list => list
                .iter()
                .map(|(s, e)| {
                    format!(
                        "{} → {}",
                        fmt_epoch_short(*s, TimeScale::TDB),
                        fmt_epoch_short(*e, TimeScale::TDB)
                    )
                })
                .collect::<Vec<_>>()
                .join(" & "),
        };

        let gap_txt = if cov.gaps.is_empty() {
            r#"<span class="av-pill-ok">None</span>"#.to_string()
        } else {
            let first = &cov.gaps[0];
            format!(
                r#"<span class="av-pill-err">{} gap(s)</span> {} ({})"#,
                cov.gaps.len(),
                esc_html(&first.label),
                fmt_duration_compact(first.start, first.end)
            )
        };

        // Build normalized Gantt timeline
        let mut gantt_rows = String::new();
        if let Some((min_s, max_e)) = cov.total_span {
            let total_s = (max_e - min_s).to_seconds().max(1.0);
            let pct = |ep: Epoch| -> f64 {
                (((ep - min_s).to_seconds() / total_s) * 100.0).clamp(0.0, 100.0)
            };

            // Group rows by (kind, id)
            let mut groups: BTreeMap<(&'static str, NaifId), Vec<&SegmentRow>> = BTreeMap::new();
            for s in &cov.segments {
                groups.entry((s.kind, s.id)).or_default().push(s);
            }

            // Axis row
            let mut ticks = String::new();
            for i in 0..=4 {
                let ep = min_s + (total_s * (i as f64 / 4.0)) * Unit::Second;
                let s = ep.to_gregorian_str(TimeScale::TDB);
                let short = s.split('T').next().unwrap_or(&s);
                let _ = write!(ticks, r#"<span>{}</span>"#, esc_html(short));
            }
            let _ = write!(
                gantt_rows,
                r#"<div class="av-gantt-row"><div class="av-sub" style="font-weight:600">Entity / Kernel</div><div style="display:flex;justify-content:space-between;font-size:11px;color:var(--av-muted)" class="av-mono">{ticks}</div></div>"#
            );

            for ((kind, _id), segs) in &groups {
                let color = if *kind == "SPK" {
                    "var(--av-spk)"
                } else {
                    "var(--av-bpc)"
                };
                let label = format!("{kind}: {}", segs[0].label);
                let mut track = String::new();
                // Overlap shading
                for (os, oe) in &cov.common_overlaps {
                    let l = pct(*os);
                    let w = (pct(*oe) - l).max(0.4);
                    let _ = write!(
                        track,
                        r#"<div class="av-gantt-overlap" style="left:{l:.3}%;width:{w:.3}%"></div>"#
                    );
                }
                // Bars
                for seg in segs {
                    let l = pct(seg.start);
                    let w = (pct(seg.end) - l).max(0.6);
                    let info = format!(
                        "{} | {} | {} → {} ({}) | {}",
                        seg.label,
                        seg.kernel,
                        fmt_epoch_short(seg.start, TimeScale::TDB),
                        fmt_epoch_short(seg.end, TimeScale::TDB),
                        fmt_duration_compact(seg.start, seg.end),
                        seg.data_type
                    );
                    let _ = write!(
                        track,
                        r#"<button type="button" class="av-gantt-bar" style="left:{l:.3}%;width:{w:.3}%;background:{color}" data-info="{}" title="{}">{}</button>"#,
                        esc_html(&info),
                        esc_html(&info),
                        esc_html(&seg.kernel)
                    );
                }
                // Gaps for this entity
                for g in cov
                    .gaps
                    .iter()
                    .filter(|g| g.kind == *kind && g.id == segs[0].id)
                {
                    let l = pct(g.start);
                    let w = (pct(g.end) - l).max(0.6);
                    let tip = format!(
                        "GAP for {}: {} → {} ({}) between {} and {}",
                        g.label,
                        fmt_epoch_short(g.start, TimeScale::TDB),
                        fmt_epoch_short(g.end, TimeScale::TDB),
                        fmt_duration_compact(g.start, g.end),
                        g.prev_kernel,
                        g.next_kernel
                    );
                    let _ = write!(
                        track,
                        r#"<div class="av-gantt-gap" style="left:{l:.3}%;width:{w:.3}%" title="{}"></div>"#,
                        esc_html(&tip)
                    );
                }
                let _ = write!(
                    gantt_rows,
                    r#"<div class="av-gantt-row"><div class="av-gantt-label"><span style="color:{color};font-weight:700">{kind}</span>: {}</div><div class="av-gantt-track">{track}</div></div>"#,
                    esc_html(&segs[0].label.replace(&format!("{kind}: "), ""))
                );
                let _ = label;
            }

            // Static/timeless dataset rows (PCA/SCA/EPA/LDA)
            let static_rows: Vec<(&str, &str, String)> = [
                (
                    "PCA",
                    "var(--av-pca)",
                    self.planetary_data.keys().cloned().collect::<Vec<_>>(),
                ),
                (
                    "SCA",
                    "var(--av-sca)",
                    self.spacecraft_data.keys().cloned().collect::<Vec<_>>(),
                ),
                (
                    "EPA",
                    "var(--av-epa)",
                    self.euler_param_data.keys().cloned().collect::<Vec<_>>(),
                ),
                (
                    "LDA",
                    "var(--av-lda)",
                    self.location_data.keys().cloned().collect::<Vec<_>>(),
                ),
            ]
            .into_iter()
            .filter_map(|(k, c, names)| {
                if names.is_empty() {
                    None
                } else {
                    Some((k, c, names.join(", ")))
                }
            })
            .collect();

            for (kind, color, names) in static_rows {
                let _ = write!(
                    gantt_rows,
                    r#"<div class="av-gantt-row"><div class="av-gantt-label"><span style="color:{color};font-weight:700">{kind}</span>: timeless constants</div><div class="av-gantt-track"><div class="av-gantt-bar" style="left:0%;width:100%;background:{color};cursor:default" title="{kind}: {}">{kind} &middot; {}</div></div></div>"#,
                    esc_html(&names),
                    esc_html(&names)
                );
            }
        } else {
            gantt_rows.push_str(
                r#"<div class="av-empty">Load at least one SPK or BPC kernel to render coverage bars.</div>"#,
            );
        }

        // Build Translation & Orientation trees as JSON
        let mut trans_edges: BTreeSet<(NaifId, NaifId, String)> = BTreeSet::new();
        for s in cov.segments.iter().filter(|s| s.kind == "SPK") {
            trans_edges.insert((s.center_or_parent, s.id, s.kernel.clone()));
        }
        let mut orient_edges: BTreeSet<(NaifId, NaifId, String)> = BTreeSet::new();
        for s in cov.segments.iter().filter(|s| s.kind == "BPC") {
            orient_edges.insert((s.center_or_parent, s.id, format!("BPC {}", s.kernel)));
        }
        for (alias, ds) in &self.planetary_data {
            for (_opt_id, opt_name) in ds.lut.entries().values() {
                let p = if let Some(id) = _opt_id {
                    ds.get_by_id(*id).ok()
                } else if let Some(n) = opt_name {
                    ds.get_by_name(n).ok()
                } else {
                    None
                };
                if let Some(pd) = p
                    && pd.object_id != pd.parent_id
                {
                    orient_edges.insert((pd.parent_id, pd.object_id, format!("PCA {alias}")));
                }
            }
        }
        for (alias, ds) in &self.euler_param_data {
            for (opt_id, opt_name) in ds.lut.entries().values() {
                let q = if let Some(id) = opt_id {
                    ds.get_by_id(*id).ok()
                } else if let Some(n) = opt_name {
                    ds.get_by_name(n).ok()
                } else {
                    None
                };
                if let Some(ep) = q
                    && ep.from != ep.to
                {
                    orient_edges.insert((ep.from, ep.to, format!("EPA {alias}")));
                }
            }
        }

        let trans_json = edges_to_json(&trans_edges, false);
        let orient_json = edges_to_json(&orient_edges, true);

        format!(
            r#"<div class="anise-viz" id="{uid}"><style>{SCOPED_CSS}</style>
<div class="av-header">
  <h2 class="av-title">ANISE Almanac: Coverage Timeline &amp; Kinematic Hierarchy</h2>
  <span class="av-sub">Time Scale: TDB &middot; Click any bar or tree node to inspect</span>
</div>
<div class="av-kpis">
  <div class="av-kpi"><div class="av-kpi-label">Total Span</div><div class="av-kpi-val av-mono">{span_txt}</div></div>
  <div class="av-kpi"><div class="av-kpi-label">Common Query Window (Overlap)</div><div class="av-kpi-val av-mono" style="color:var(--av-ok)">{overlap_txt}</div></div>
  <div class="av-kpi"><div class="av-kpi-label">Critical Gaps</div><div class="av-kpi-val">{gap_txt}</div></div>
</div>
<div class="av-panel" style="margin-bottom:10px">
  <div class="av-panel-title">Horizontal Coverage Timeline (Gantt)</div>
  <div class="av-gantt-wrap">{gantt_rows}</div>
  <div class="av-gantt-info" id="{uid}_info">Select a segment bar above to view exact bounds, kernel name, and data type.</div>
</div>
<div class="av-grid-2">
  <div class="av-panel av-tree">
    <div class="av-panel-title">Translation Tree (SPK: Position &amp; Velocity Only)</div>
    <div id="{uid}_t_tree"></div>
    <div class="av-gantt-info av-mono" id="{uid}_t_path">Click any node to highlight its path to root.</div>
  </div>
  <div class="av-panel av-tree">
    <div class="av-panel-title">Orientation &amp; Frame Transformation Tree (BPC / PCA / EPA)</div>
    <div id="{uid}_o_tree"></div>
    <div class="av-gantt-info av-mono" id="{uid}_o_path">Click any node to highlight its transform chain.</div>
  </div>
</div>
<script>
(function(){{
  const root = document.getElementById({uid_j});
  if (!root) return;
  const info = document.getElementById({info_j});
  root.querySelectorAll('.av-gantt-bar[data-info]').forEach(btn => {{
    btn.addEventListener('click', () => {{ info.textContent = btn.getAttribute('data-info'); }});
  }});
  function renderTree(containerId, pathId, edges, activeCls, dotColor) {{
    const el = document.getElementById(containerId);
    const pathEl = document.getElementById(pathId);
    if (!edges.length) {{
      el.innerHTML = '<div class="av-empty">No parent→child links found in loaded kernels.</div>';
      return;
    }}
    const children = new Map(), parentOf = new Map(), labels = new Map(), srcOf = new Map();
    const allNodes = new Set();
    edges.forEach(e => {{
      allNodes.add(e.p); allNodes.add(e.c);
      labels.set(e.p, e.pl); labels.set(e.c, e.cl);
      if (!children.has(e.p)) children.set(e.p, []);
      if (!children.get(e.p).includes(e.c)) children.get(e.p).push(e.c);
      if (!parentOf.has(e.c)) parentOf.set(e.c, e.p);
      srcOf.set(e.c, e.src);
    }});
    const roots = [...allNodes].filter(id => !parentOf.has(id));
    let selected = null;
    function pathSet(id) {{
      const s = new Set(), p = [];
      let cur = id, guard = 0;
      while (cur !== undefined && guard++ < 64) {{
        s.add(cur); p.push(labels.get(cur) || String(cur));
        cur = parentOf.get(cur);
      }}
      return {{ set: s, text: p.join(' → ') }};
    }}
    function buildUl(ids, seen) {{
      let html = '<ul>';
      ids.forEach(id => {{
        if (seen.has(id)) return;
        const nextSeen = new Set(seen); nextSeen.add(id);
        const kids = children.get(id) || [];
        const src = srcOf.get(id) ? ` <span class="av-sub">[${{srcOf.get(id)}}]</span>` : '';
        html += `<li><button type="button" class="av-tree-node" data-id="${{id}}"><span class="av-dot" style="background:${{dotColor}}"></span><span>${{labels.get(id)}}${{src}}</span></button>`;
        if (kids.length) html += buildUl(kids, nextSeen);
        html += '</li>';
      }});
      return html + '</ul>';
    }}
    el.innerHTML = buildUl(roots, new Set());
    el.querySelectorAll('.av-tree-node').forEach(btn => {{
      btn.addEventListener('click', () => {{
        selected = Number(btn.getAttribute('data-id'));
        const res = pathSet(selected);
        el.querySelectorAll('.av-tree-node').forEach(b => {{
          b.classList.toggle(activeCls, res.set.has(Number(b.getAttribute('data-id'))));
        }});
        pathEl.textContent = 'Selected chain: ' + res.text;
      }});
    }});
  }}
  renderTree({t_tree_j}, {t_path_j}, {trans_json}, 'active', 'var(--av-spk)');
  renderTree({o_tree_j}, {o_path_j}, {orient_json}, 'active-orient', 'var(--av-bpc)');
}})();
</script></div>"#,
            uid_j = esc_json(&uid),
            info_j = esc_json(&format!("{uid}_info")),
            t_tree_j = esc_json(&format!("{uid}_t_tree")),
            t_path_j = esc_json(&format!("{uid}_t_path")),
            o_tree_j = esc_json(&format!("{uid}_o_tree")),
            o_path_j = esc_json(&format!("{uid}_o_path")),
        )
    }

    /// Evaluates real states across `[start_epoch, end_epoch]` and renders an interactive
    /// epoch-driven analysis widget (Range/Range-Rate vs. Epoch, Ground Station AER vs.
    /// TerrainMask, and a draggable 3D kinematic geometry canvas).
    ///
    /// Epochs where interpolation fails (e.g., coverage gaps) are recorded explicitly as gaps
    /// rather than extrapolated.
    #[allow(clippy::too_many_arguments)]
    pub fn analysis_html(
        &self,
        target_id: NaifId,
        observer_id: NaifId,
        frame_id: NaifId,
        start_epoch: Option<Epoch>,
        end_epoch: Option<Epoch>,
        samples: usize,
        time_scale: TimeScale,
        location_id: Option<NaifId>,
    ) -> AlmanacResult<String> {
        let n = samples.clamp(8, 500);
        let observer = Frame::new(observer_id, frame_id);

        // Determine default span from target's SPK domain if omitted
        let (s_ep, e_ep) = match (start_epoch, end_epoch) {
            (Some(s), Some(e)) => (s, e),
            (s_opt, e_opt) => {
                let dom = self.spk_domain(target_id).map_err(|err| {
                    AlmanacError::GenericError {
                        err: format!("could not infer coverage window for {target_id}: {err}"),
                    }
                })?;
                (s_opt.unwrap_or(dom.0), e_opt.unwrap_or(dom.1))
            }
        };
        let span_s = (e_ep - s_ep).to_seconds().max(1.0);

        // Optional PCA body ellipsoid for observer (3D wireframe)
        let obs_radii = self
            .frame_info(observer)
            .ok()
            .and_then(|f| f.shape)
            .map(|sh| {
                (
                    sh.semi_major_equatorial_radius_km,
                    sh.semi_minor_equatorial_radius_km,
                    sh.polar_radius_km,
                )
            });

        // Optional LDA terrain mask profile for Azimuth/Elevation plot
        let loc_obj = location_id.and_then(|lid| self.location_from_id(lid).ok());
        let mask_json = if let Some(loc) = &loc_obj {
            let mut pts = Vec::new();
            for deg in (0..=360).step_by(5) {
                let az = deg as f64;
                let el = loc.elevation_mask_at_azimuth_deg(az);
                pts.push(format!("[{az:.1},{el:.2}]"));
            }
            format!("[{}]", pts.join(","))
        } else {
            "[]".to_string()
        };

        let mut rows_json = Vec::with_capacity(n);
        let mut valid_count = 0usize;
        let mut gap_count = 0usize;

        for i in 0..n {
            let frac = i as f64 / (n - 1) as f64;
            let ep = s_ep + (span_s * frac) * Unit::Second;
            let ep_label = fmt_epoch_short(ep, time_scale);

            match self.state_of(target_id, observer, ep, Aberration::NONE) {
                Ok(st) => {
                    valid_count += 1;
                    let r = st.radius_km;
                    let v = st.velocity_km_s;
                    let range = r.norm();
                    let speed = v.norm();
                    let r_rate = if range > 1e-9 { r.dot(&v) / range } else { 0.0 };

                    let (az_j, el_j, mask_j) = if let Some(lid) = location_id {
                        match self.azimuth_elevation_range_sez_from_location_id(
                            st,
                            lid,
                            None,
                            Aberration::NONE,
                        ) {
                            Ok(aer) if aer.is_valid() => (
                                js_num(aer.azimuth_deg),
                                js_num(aer.elevation_deg),
                                aer.mask_deg.map(js_num).unwrap_or_else(|| "null".to_string()),
                            ),
                            _ => ("null".to_string(), "null".to_string(), "null".to_string()),
                        }
                    } else {
                        ("null".to_string(), "null".to_string(), "null".to_string())
                    };

                    rows_json.push(format!(
                        r#"{{"t":{},"ok":true,"x":{},"y":{},"z":{},"r":{},"rr":{},"v":{},"az":{az_j},"el":{el_j},"m":{mask_j}}}"#,
                        esc_json(&ep_label),
                        js_num(r.x),
                        js_num(r.y),
                        js_num(r.z),
                        js_num(range),
                        js_num(r_rate),
                        js_num(speed),
                    ));
                }
                Err(_) => {
                    gap_count += 1;
                    rows_json.push(format!(
                        r#"{{"t":{},"ok":false}}"#,
                        esc_json(&ep_label),
                    ));
                }
            }
        }

        let uid = format!("av_an_{:x}", (self as *const Almanac as usize) ^ n);
        let target_lbl = body_label(target_id);
        let obs_lbl = match location_id {
            Some(lid) => format!("{} / Location {lid}", body_label(observer_id)),
            None => body_label(observer_id),
        };
        let frame_lbl = orient_label(frame_id);
        let body_r = obs_radii.map(|r| r.0).unwrap_or(6378.137);

        Ok(format!(
            r#"<div class="anise-viz" id="{uid}"><style>{SCOPED_CSS}</style>
<div class="av-header">
  <h2 class="av-title">ANISE Epoch-Driven Analysis: {} vs. {}</h2>
  <span class="av-sub">Frame: {} &middot; {} valid / {} gap sample(s) (No Extrapolation)</span>
</div>
<div class="av-meta-grid">
  <div class="av-meta-cell"><span>Target</span><strong>{}</strong></div>
  <div class="av-meta-cell"><span>Observer / Station</span><strong>{}</strong></div>
  <div class="av-meta-cell"><span>Reference Frame</span><strong>{}</strong></div>
  <div class="av-meta-cell"><span>Time Scale</span><strong class="av-mono">{time_scale}</strong></div>
</div>
<div class="av-ctrl-bar">
  <strong style="white-space:nowrap">Epoch Scrubber</strong>
  <input id="{uid}_sl" type="range" min="0" max="{max_i}" value="0" />
  <span id="{uid}_ep" class="av-mono"></span>
  <span id="{uid}_st"></span>
</div>
<div class="av-kpis">
  <div class="av-kpi"><div class="av-kpi-label">Range / Range Rate</div><div id="{uid}_r" class="av-kpi-val av-mono">—</div></div>
  <div class="av-kpi"><div class="av-kpi-label">Speed</div><div id="{uid}_v" class="av-kpi-val av-mono">—</div></div>
  <div class="av-kpi"><div class="av-kpi-label">Azimuth / Elevation</div><div id="{uid}_aer" class="av-kpi-val av-mono">—</div></div>
  <div class="av-kpi"><div class="av-kpi-label">Visibility vs. Mask</div><div id="{uid}_vis" class="av-kpi-val">—</div></div>
</div>
<div class="av-grid-3">
  <div class="av-panel">
    <div class="av-panel-title">Range &amp; Range-Rate vs. Epoch</div>
    <svg id="{uid}_ts" viewBox="0 0 420 265" style="width:100%;height:auto;display:block"></svg>
  </div>
  <div class="av-panel">
    <div class="av-panel-title">Ground Station Visibility (Az vs. El)</div>
    <svg id="{uid}_aer_svg" viewBox="0 0 420 265" style="width:100%;height:auto;display:block"></svg>
  </div>
  <div class="av-panel">
    <div class="av-panel-title">3D Kinematic Geometry (drag to rotate)</div>
    <canvas id="{uid}_cv" class="av-canvas"></canvas>
  </div>
</div>
<script>
(function(){{
  const data = [{data_rows}];
  const mask = {mask_json};
  const bodyR = {body_r:.3};
  const sl = document.getElementById({sl_j});
  const epEl = document.getElementById({ep_j});
  const stEl = document.getElementById({st_j});
  const rEl = document.getElementById({r_j});
  const vEl = document.getElementById({v_j});
  const aerEl = document.getElementById({aer_j});
  const visEl = document.getElementById({vis_j});
  const tsSvg = document.getElementById({ts_j});
  const aerSvg = document.getElementById({aer_svg_j});
  const cv = document.getElementById({cv_j});
  const ctx = cv.getContext('2d');
  const maxR = Math.max(bodyR * 1.5, ...data.filter(d => d.ok).map(d => d.r), 1);

  let yaw = 0.65, pitch = 0.42, drag = false, lx = 0, ly = 0;
  function cssVar(name, fb) {{
    return getComputedStyle(cv.closest('.anise-viz')).getPropertyValue(name).trim() || fb;
  }}

  function drawTs(idx) {{
    const valid = data.map((d,i) => ({{...d, i}})).filter(d => d.ok);
    if (!valid.length) {{
      tsSvg.innerHTML = '<text x="210" y="132" text-anchor="middle" fill="var(--av-muted)" font-size="12">No valid SPK samples in range</text>';
      return;
    }}
    const rMin = Math.min(...valid.map(d => d.r)), rMax = Math.max(...valid.map(d => d.r));
    const rrMin = Math.min(...valid.map(d => d.rr)), rrMax = Math.max(...valid.map(d => d.rr));
    const rSpan = Math.max(rMax - rMin, 1), rrSpan = Math.max(rrMax - rrMin, 1e-3);
    const pL = 52, pR = 14, W = 420, pw = W - pL - pR;
    const mx = i => pL + (i / Math.max(data.length - 1, 1)) * pw;
    const mr = r => 24 + (1 - (r - rMin) / rSpan) * 84;
    const mrr = rr => 152 + (1 - (rr - rrMin) / rrSpan) * 84;
    let rPath = '', rrPath = '', open = false;
    data.forEach((d, i) => {{
      if (!d.ok) {{ open = false; return; }}
      const cmd = open ? 'L' : 'M';
      rPath += `${{cmd}}${{mx(i).toFixed(1)}},${{mr(d.r).toFixed(1)}} `;
      rrPath += `${{cmd}}${{mx(i).toFixed(1)}},${{mrr(d.rr).toFixed(1)}} `;
      open = true;
    }});
    const cx = mx(idx);
    const cur = data[idx];
    const dotR = cur.ok ? `<circle cx="${{cx}}" cy="${{mr(cur.r)}}" r="4" fill="var(--av-spk)"/>` : '';
    const dotRR = cur.ok ? `<circle cx="${{cx}}" cy="${{mrr(cur.rr)}}" r="4" fill="var(--av-sca)"/>` : '';
    tsSvg.innerHTML = `
      <text x="${{pL}}" y="15" font-size="11" fill="var(--av-muted)">Range (km)</text>
      <text x="${{pL-6}}" y="30" font-size="10" text-anchor="end" fill="var(--av-muted)">${{rMax.toFixed(0)}}</text>
      <text x="${{pL-6}}" y="110" font-size="10" text-anchor="end" fill="var(--av-muted)">${{rMin.toFixed(0)}}</text>
      <line x1="${{pL}}" y1="108" x2="${{W-pR}}" y2="108" stroke="var(--av-border)"/>
      <path d="${{rPath}}" fill="none" stroke="var(--av-spk)" stroke-width="2"/>
      <text x="${{pL}}" y="143" font-size="11" fill="var(--av-muted)">Range-Rate (km/s)</text>
      <text x="${{pL-6}}" y="158" font-size="10" text-anchor="end" fill="var(--av-muted)">${{rrMax.toFixed(2)}}</text>
      <text x="${{pL-6}}" y="238" font-size="10" text-anchor="end" fill="var(--av-muted)">${{rrMin.toFixed(2)}}</text>
      <line x1="${{pL}}" y1="236" x2="${{W-pR}}" y2="236" stroke="var(--av-border)"/>
      <path d="${{rrPath}}" fill="none" stroke="var(--av-sca)" stroke-width="1.8"/>
      <line x1="${{cx}}" y1="18" x2="${{cx}}" y2="244" stroke="var(--av-fg)" stroke-opacity="0.45" stroke-dasharray="4 3"/>
      ${{dotR}}${{dotRR}}
    `;
  }}

  function drawAer(idx) {{
    const pts = data.filter(d => d.ok && d.az !== null && d.el !== null);
    if (!pts.length) {{
      aerSvg.innerHTML = '<text x="210" y="132" text-anchor="middle" fill="var(--av-muted)" font-size="12">Pass location_id (LDA) to plot Az/El &amp; TerrainMask</text>';
      return;
    }}
    const pL = 38, pR = 14, pT = 20, pB = 28, W = 420, H = 265, pw = W - pL - pR, ph = H - pT - pB;
    const mx = az => pL + (az / 360) * pw;
    const my = el => pT + (1 - (el + 10) / 100) * ph;
    let mPoly = '';
    if (mask.length) {{
      mPoly = `<polygon points="${{pL}},${{pT+ph}} ` + mask.map(p => `${{mx(p[0]).toFixed(1)}},${{my(p[1]).toFixed(1)}}`).join(' ') + ` ${{pL+pw}},${{pT+ph}}" fill="rgba(239,68,68,0.18)" stroke="var(--av-err)" stroke-width="1.4"/>`;
    }}
    const path = pts.map((p, i) => `${{i ? 'L' : 'M'}}${{mx(p.az).toFixed(1)}},${{my(p.el).toFixed(1)}}`).join(' ');
    const cur = data[idx];
    const dot = (cur.ok && cur.az !== null) ? `<circle cx="${{mx(cur.az)}}" cy="${{my(cur.el)}}" r="5" fill="${{(cur.el >= (cur.m || 0)) ? 'var(--av-ok)' : 'var(--av-err)'}}" stroke="var(--av-card)" stroke-width="1.5"/>` : '';
    aerSvg.innerHTML = `
      <line x1="${{pL}}" y1="${{my(0)}}" x2="${{W-pR}}" y2="${{my(0)}}" stroke="var(--av-border)" stroke-dasharray="3 3"/>
      <line x1="${{pL}}" y1="${{pT+ph}}" x2="${{W-pR}}" y2="${{pT+ph}}" stroke="var(--av-border)"/>
      <line x1="${{pL}}" y1="${{pT}}" x2="${{pL}}" y2="${{pT+ph}}" stroke="var(--av-border)"/>
      ${{mPoly}}
      <path d="${{path}}" fill="none" stroke="var(--av-lda)" stroke-width="2"/>
      ${{dot}}
      <text x="${{pL}}" y="${{H-8}}" font-size="10" fill="var(--av-muted)">0° N</text>
      <text x="${{pL+pw/2}}" y="${{H-8}}" font-size="10" text-anchor="middle" fill="var(--av-muted)">180° S</text>
      <text x="${{pL+pw}}" y="${{H-8}}" font-size="10" text-anchor="end" fill="var(--av-muted)">360°</text>
      <text x="${{pL-5}}" y="${{my(90)+4}}" font-size="10" text-anchor="end" fill="var(--av-muted)">90°</text>
      <text x="${{pL-5}}" y="${{my(0)+4}}" font-size="10" text-anchor="end" fill="var(--av-muted)">0°</text>
    `;
  }}

  function draw3d(idx) {{
    const rect = cv.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    if (rect.width === 0) return;
    cv.width = rect.width * dpr; cv.height = rect.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = rect.width, h = rect.height;
    ctx.clearRect(0, 0, w, h);
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const scale = Math.min(w, h) * 0.36;
    function proj(x, y, z) {{
      const nx = x / maxR, ny = y / maxR, nz = z / maxR;
      const x1 = nx * cy - ny * sy, y1 = nx * sy + ny * cy;
      const y2 = y1 * cp - nz * sp, z2 = y1 * sp + nz * cp;
      return [w / 2 + x1 * scale, h / 2 - z2 * scale, y2];
    }}
    const cMuted = cssVar('--av-muted', '#949ca8');
    const cSpk = cssVar('--av-spk', '#3b82f6');
    const cBpc = cssVar('--av-bpc', '#8b5cf6');
    const cLda = cssVar('--av-lda', '#14b8a6');
    // Reference triad
    [[maxR*0.6,0,0,'X'],[0,maxR*0.6,0,'Y'],[0,0,maxR*0.6,'Z']].forEach(ax => {{
      const o = proj(0,0,0), e = proj(ax[0],ax[1],ax[2]);
      ctx.beginPath(); ctx.strokeStyle = cMuted; ctx.lineWidth = 1; ctx.setLineDash([3,3]);
      ctx.moveTo(o[0],o[1]); ctx.lineTo(e[0],e[1]); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = cMuted; ctx.font = '11px monospace'; ctx.fillText(ax[3], e[0]+3, e[1]+3);
    }});
    // Central body wireframe
    const br = Math.max(bodyR, maxR * 0.14);
    ctx.strokeStyle = cBpc; ctx.globalAlpha = 0.55; ctx.lineWidth = 1;
    [0, 0.55, -0.55].forEach(lat => {{
      ctx.beginPath();
      for (let i = 0; i <= 36; i++) {{
        const a = (i / 36) * Math.PI * 2;
        const p = proj(br*Math.cos(lat)*Math.cos(a), br*Math.cos(lat)*Math.sin(a), br*Math.sin(lat));
        i ? ctx.lineTo(p[0],p[1]) : ctx.moveTo(p[0],p[1]);
      }}
      ctx.stroke();
    }});
    ctx.globalAlpha = 1;
    // Orbit curve
    ctx.beginPath(); ctx.strokeStyle = cSpk; ctx.lineWidth = 2;
    let open = false;
    data.forEach(d => {{
      if (!d.ok) {{ open = false; return; }}
      const p = proj(d.x, d.y, d.z);
      open ? ctx.lineTo(p[0],p[1]) : ctx.moveTo(p[0],p[1]);
      open = true;
    }});
    ctx.stroke();
    // Active point & LOS vector
    const cur = data[idx];
    if (cur && cur.ok) {{
      const o = proj(0,0,0), p = proj(cur.x, cur.y, cur.z);
      ctx.beginPath(); ctx.strokeStyle = cLda; ctx.lineWidth = 1.5; ctx.setLineDash([4,3]);
      ctx.moveTo(o[0],o[1]); ctx.lineTo(p[0],p[1]); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.fillStyle = cLda; ctx.arc(p[0],p[1],5,0,Math.PI*2); ctx.fill();
    }}
  }}

  function update() {{
    const idx = parseInt(sl.value, 10);
    const d = data[idx];
    epEl.textContent = d.t;
    if (!d.ok) {{
      stEl.innerHTML = '<span class="av-pill-err">GAP &mdash; No Data</span>';
      rEl.textContent = '—'; vEl.textContent = '—'; aerEl.textContent = '—'; visEl.textContent = 'Out of bounds';
    }} else {{
      stEl.innerHTML = '<span class="av-pill-ok">Interpolation Valid</span>';
      rEl.textContent = `${{d.r.toLocaleString(undefined,{{maximumFractionDigits:2}})}} km (${{d.rr.toFixed(3)}} km/s)`;
      vEl.textContent = `${{d.v.toFixed(3)}} km/s`;
      if (d.az !== null) {{
        aerEl.textContent = `${{d.az.toFixed(1)}}° / ${{d.el.toFixed(1)}}°`;
        const m = d.m === null ? 0 : d.m;
        const margin = d.el - m;
        visEl.innerHTML = margin >= 0
          ? `<span class="av-pill-ok">VISIBLE</span> (+${{margin.toFixed(1)}}°)`
          : `<span class="av-pill-err">BLOCKED</span> (${{margin.toFixed(1)}}°)`;
      }} else {{
        aerEl.textContent = 'N/A'; visEl.textContent = 'No station selected';
      }}
    }}
    drawTs(idx); drawAer(idx); draw3d(idx);
  }}

  sl.addEventListener('input', update);
  cv.addEventListener('pointerdown', e => {{ drag = true; lx = e.clientX; ly = e.clientY; cv.setPointerCapture(e.pointerId); }});
  cv.addEventListener('pointermove', e => {{
    if (!drag) return;
    yaw -= (e.clientX - lx) * 0.01;
    pitch = Math.max(-1.3, Math.min(1.3, pitch + (e.clientY - ly) * 0.01));
    lx = e.clientX; ly = e.clientY;
    draw3d(parseInt(sl.value, 10));
  }});
  cv.addEventListener('pointerup', () => drag = false);
  window.addEventListener('resize', () => draw3d(parseInt(sl.value, 10)));
  update();
}})();
</script></div>"#,
            esc_html(&target_lbl),
            esc_html(&obs_lbl),
            esc_html(&frame_lbl),
            valid_count,
            gap_count,
            esc_html(&target_lbl),
            esc_html(&obs_lbl),
            esc_html(&frame_lbl),
            max_i = n.saturating_sub(1),
            data_rows = rows_json.join(","),
            mask_json = mask_json,
            body_r = body_r,
            sl_j = esc_json(&format!("{uid}_sl")),
            ep_j = esc_json(&format!("{uid}_ep")),
            st_j = esc_json(&format!("{uid}_st")),
            r_j = esc_json(&format!("{uid}_r")),
            v_j = esc_json(&format!("{uid}_v")),
            aer_j = esc_json(&format!("{uid}_aer")),
            vis_j = esc_json(&format!("{uid}_vis")),
            ts_j = esc_json(&format!("{uid}_ts")),
            aer_svg_j = esc_json(&format!("{uid}_aer_svg")),
            cv_j = esc_json(&format!("{uid}_cv")),
        ))
    }

    /// Wraps the inspector overview and coverage/hierarchy views into a standalone HTML document
    /// suitable for saving from `anise-cli inspect --html`.
    pub fn to_html_report(&self) -> String {
        format!(
            r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ANISE Almanac Report</title>
<style>
  body {{ margin: 0; padding: 20px; background: #0c0e12; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  @media (prefers-color-scheme: light) {{ body {{ background: #eef1f5; }} }}
  .wrap {{ max-width: 1200px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
</style>
</head>
<body><div class="wrap">{}{}</div></body></html>"#,
            self.to_html(),
            self.coverage_and_hierarchy_html(),
        )
    }
}

fn edges_to_json(edges: &BTreeSet<(NaifId, NaifId, String)>, orientation: bool) -> String {
    let mut items = Vec::with_capacity(edges.len());
    for (p, c, src) in edges {
        let pl = if orientation {
            orient_label(*p)
        } else {
            body_label(*p)
        };
        let cl = if orientation {
            orient_label(*c)
        } else {
            body_label(*c)
        };
        items.push(format!(
            r#"{{"p":{p},"c":{c},"pl":{},"cl":{},"src":{}}}"#,
            esc_json(&pl),
            esc_json(&cl),
            esc_json(src)
        ));
    }
    format!("[{}]", items.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::{
        LocationDataSet, PlanetaryDataSet,
        location::{Location, TerrainMask},
        planetocentric::{PlanetaryData, ellipsoid::Ellipsoid},
    };
    use crate::frames::FrameUid;
    use hifitime::Epoch;

    #[test]
    fn test_empty_almanac_html_renders_cleanly() {
        let a = Almanac::default();
        let html = a.to_html();
        assert!(html.contains("ANISE ALMANAC INSPECTOR"));
        assert!(html.contains("0 kernel(s)"));
        assert!(html.contains("Empty Almanac"));

        let cov = a.coverage_and_hierarchy_html();
        assert!(cov.contains("Coverage Timeline"));
        assert!(cov.contains("Translation Tree"));

        let report = a.to_html_report();
        assert!(report.starts_with("<!DOCTYPE html>"));
        assert!(report.contains("ANISE Almanac Report"));
    }

    #[test]
    fn test_html_includes_pca_and_lda_tables() {
        let mut pds = PlanetaryDataSet::default();
        let earth = PlanetaryData {
            object_id: 399,
            parent_id: 1,
            mu_km3_s2: 398600.4418,
            shape: Some(Ellipsoid::from_spheroid(6378.137, 6356.752)),
            ..Default::default()
        };
        pds.push(earth, Some(399), Some("EARTH")).unwrap();

        let mut lds = LocationDataSet::default();
        let dss14 = Location {
            latitude_deg: 35.4269,
            longitude_deg: 243.1105,
            height_km: 1.001,
            frame: FrameUid {
                ephemeris_id: 399,
                orientation_id: 3000,
                force_inertial: false,
                frozen_epoch: None,
            },
            terrain_mask: vec![
                TerrainMask {
                    azimuth_deg: 0.0,
                    elevation_mask_deg: 5.0,
                },
                TerrainMask {
                    azimuth_deg: 180.0,
                    elevation_mask_deg: 12.0,
                },
            ],
            terrain_mask_ignored: false,
        };
        lds.push(dss14, Some(399014), Some("Goldstone DSS-14"))
            .unwrap();

        let almanac = Almanac::default()
            .with_planetary_data_as(pds, Some("pck08.pca".to_string()))
            .with_location_data_as(lds, Some("stations.lda".to_string()));

        let html = almanac.to_html();
        assert!(html.contains("pck08.pca"));
        assert!(html.contains("EARTH"));
        assert!(html.contains("398600.441800"));
        assert!(html.contains("stations.lda"));
        assert!(html.contains("Goldstone DSS-14"));
        assert!(html.contains("2 pts (5.0°–12.0°)"));

        let cov = almanac.coverage_and_hierarchy_html();
        assert!(cov.contains("PCA pck08.pca"));
        assert!(cov.contains("timeless constants"));
    }

    #[test]
    fn test_interval_overlap_and_gap_detection() {
        let e = |d: f64| Epoch::from_gregorian_utc_at_midnight(2025, 1, 1) + d * Unit::Day;
        let a = merge_intervals(vec![(e(0.0), e(10.0)), (e(20.0), e(30.0))]);
        let b = merge_intervals(vec![(e(5.0), e(25.0))]);
        let inter = intersect_interval_sets(&a, &b);
        assert_eq!(inter.len(), 2);
        assert_eq!(inter[0], (e(5.0), e(10.0)));
        assert_eq!(inter[1], (e(20.0), e(25.0)));
    }
}
