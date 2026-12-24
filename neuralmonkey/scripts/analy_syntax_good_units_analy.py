# """
# """

# import sys
# import numpy as np
# from pythonlib.tools.plottools import savefig
# from pythonlib.tools.pandastools import append_col_with_grp_index
# import os
# import matplotlib.pyplot as plt
# import seaborn as sns
# from pythonlib.tools.pandastools import append_col_with_grp_index
# from neuralmonkey.scripts.analy_syntax_good_eucl_state_MULT import map_bregion_to_color
# from pythonlib.tools.pandastools import plot_class_kde


# def _bregion_order(df):
#     bregs = [br for br in map_bregion_to_color if br in df["bregion"].unique()]
#     bregs += [br for br in sorted(df["bregion"].unique()) if br not in bregs]
#     return bregs

# ############################
# # (B) Summary plots
# ############################
# def _scatter_panels(df, xcol, ycol, color_by, title, path_suffix, color_label=None):
#     """Per-bregion scatter panels + labeled scatter (no overview)."""
#     from matplotlib.colors import Normalize
#     import matplotlib as mpl

#     df = df.dropna(subset=[xcol, ycol]).copy()
#     if len(df) == 0:
#         print("empty", title)
#         return
#     color_label = color_label or color_by
#     bregs = _bregion_order(df)

#     has_color = color_by in df.columns and np.isfinite(df[color_by]).any()
#     if has_color:
#         vmin = np.nanpercentile(df[color_by], 5)
#         vmax = np.nanpercentile(df[color_by], 95)
#         if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
#             vmin, vmax = np.nanmin(df[color_by]), np.nanmax(df[color_by])
#         norm = Normalize(vmin=vmin, vmax=vmax)
#         cmap = plt.cm.coolwarm
#     else:
#         norm, cmap = None, None

#     lims = [
#         min(df[xcol].min(), df[ycol].min(), 0) - 0.02,
#         max(df[xcol].max(), df[ycol].max()) + 0.02,
#     ]

#     # per-bregion panels
#     ncols = min(4, len(bregs))
#     nrows = int(np.ceil(len(bregs) / ncols))
#     fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows),
#                              sharex=True, sharey=True, squeeze=False)
#     sc = None
#     for ax, br in zip(axes.flat, bregs):
#         d = df[df["bregion"] == br]
#         if has_color:
#             sc = ax.scatter(d[xcol], d[ycol], c=d[color_by], cmap=cmap, norm=norm,
#                             s=30, alpha=0.85, edgecolors="k", linewidths=0.3)
#         else:
#             ax.scatter(d[xcol], d[ycol], c=map_bregion_to_color.get(br, "k"),
#                        s=30, alpha=0.85, edgecolors="k", linewidths=0.3)
#         ax.plot(lims, lims, "k--", lw=0.7, alpha=0.35)
#         ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
#         ax.set_title(f"{br} (n={len(d)})", color=map_bregion_to_color.get(br, "k"))
#         ax.set_xlabel(xcol); ax.set_ylabel(ycol)
#     for ax in axes.flat[len(bregs):]:
#         ax.axis("off")
#     fig.suptitle(title, y=1.01)
#     if sc is not None:
#         fig.colorbar(sc, ax=axes, shrink=0.6, label=color_label)
#     fig.tight_layout()
#     savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_by_bregion.pdf")

#     # unit-ID labeled version
#     fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.3 * nrows),
#                              sharex=True, sharey=True, squeeze=False)
#     for ax, br in zip(axes.flat, bregs):
#         d = df[df["bregion"] == br]
#         if has_color:
#             ax.scatter(d[xcol], d[ycol], c=d[color_by], cmap=cmap, norm=norm,
#                        s=22, alpha=0.75, edgecolors="k", linewidths=0.3)
#         else:
#             ax.scatter(d[xcol], d[ycol], c=map_bregion_to_color.get(br, "k"),
#                        s=22, alpha=0.75, edgecolors="k", linewidths=0.3)
#         for _, r in d.iterrows():
#             ax.annotate(str(int(r["chan"])), (r[xcol], r[ycol]),
#                         fontsize=5, alpha=0.8, ha="left", va="bottom")
#         ax.plot(lims, lims, "k--", lw=0.7, alpha=0.35)
#         ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
#         ax.set_title(f"{br}", color=map_bregion_to_color.get(br, "k"))
#         ax.set_xlabel(xcol); ax.set_ylabel(ycol)
#     for ax in axes.flat[len(bregs):]:
#         ax.axis("off")
#     fig.suptitle(title + " [unit IDs]", y=1.01)
#     fig.tight_layout()
#     savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_by_bregion_labeled.pdf")
#     plt.close("all")


# def _kde_bregion(df, xcol, ycol, title, path_suffix):
#     """Replace overview scatter with plot_class_kde by bregion."""
#     df = df.dropna(subset=[xcol, ycol, "bregion"]).copy()
#     if len(df) < 3:
#         return
#     fig, ax = plot_class_kde(
#         df, x=xcol, y=ycol, label="bregion", levels=10, scatter=False,
#         cmap_per_class=map_bregion_to_color, ellipses=True)
#     ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
#     ax.plot([ax.get_xlim()[0], ax.get_xlim()[1]],
#             [ax.get_xlim()[0], ax.get_xlim()[1]], "k--", lw=0.7, alpha=0.35)
#     ax.set_title(title)
#     fig.tight_layout()
#     savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_kde_bregion.pdf")
#     plt.close("all")


# def _abstract_score_series(df, version):
#     """
#     version:
#       - "crg_minus_int": crg - interaction
#       - "crg_minus_epoch_int": crg - (epoch + interaction); missing epoch treated as 0
#     """
#     crg = df["eff_crg"]
#     inter = df["eff_interaction"]
#     if version == "crg_minus_int":
#         return crg - inter
#     if version == "crg_minus_epoch_int":
#         epoch = df["eff_epoch"].fillna(0.0) if "eff_epoch" in df.columns else 0.0
#         return crg - (epoch + inter)
#     raise ValueError(version)


# def _abstract_box_by_bregion(df, title, path_suffix):
#     """Bar (mean+/-SEM) + strip abstract scores — both definitions."""
#     order = _bregion_order(df)
#     pal = {br: map_bregion_to_color.get(br, "gray") for br in order}
#     versions = [
#         ("crg_minus_int", f"{SCORE}_crg - {SCORE}_interaction", "crg_minus_int"),
#         ("crg_minus_epoch_int",
#          f"{SCORE}_crg - ({SCORE}_epoch + {SCORE}_interaction)",
#          "crg_minus_epoch_int"),
#     ]
#     for version, formula, suff in versions:
#         d = df.copy()
#         d["abstract_score"] = _abstract_score_series(d, version)
#         # ~0.8x wide for easy bregion comparison
#         fig_w = 0.8 * max(5.0, 0.85 * len(order))
#         fig, ax = plt.subplots(figsize=(fig_w, 4))
#         # mean +/- SEM bars
#         sns.barplot(data=d, x="bregion", y="abstract_score", order=order,
#                     palette=pal, ax=ax, errorbar="se", capsize=0.15,
#                     width=0.7, alpha=0.55, errwidth=1.2)
#         sns.stripplot(data=d, x="bregion", y="abstract_score", order=order,
#                       hue="bregion", palette=pal, legend=False,
#                       ax=ax, alpha=0.55, size=3.5, jitter=0.22,
#                       edgecolor="k", linewidth=0.25)
#         ax.axhline(0, color="gray", ls="--", lw=0.8)
#         ax.set_title(title + "\n" + f"abstract_score = {formula}")
#         ax.set_ylabel("abstract_score (mean +/- SEM)")
#         q1, q99 = np.nanpercentile(d["abstract_score"].dropna(), [1, 99])
#         pad = 0.08 * max(q99 - q1, 0.05)
#         ax.set_ylim(q1 - pad, q99 + pad)
#         plt.xticks(rotation=45, ha="right")
#         fig.tight_layout()
#         savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_abstract_barplot_{suff}.pdf")
#         plt.close(fig)

#         # Histograms across bregions (overlaid + faceted)
#         fig, ax = plt.subplots(figsize=(6.5, 4))
#         for br in order:
#             vals = d.loc[d["bregion"] == br, "abstract_score"].dropna().values
#             if len(vals) == 0:
#                 continue
#             ax.hist(vals, bins=20, density=True, histtype="step",
#                     color=map_bregion_to_color.get(br, "gray"),
#                     lw=1.8, label=f"{br} (n={len(vals)})")
#             # light fill
#             ax.hist(vals, bins=20, density=True, histtype="stepfilled",
#                     color=map_bregion_to_color.get(br, "gray"),
#                     alpha=0.12, lw=0)
#         ax.axvline(0, color="k", ls="--", lw=0.8)
#         ax.set_xlabel("abstract_score")
#         ax.set_ylabel("density")
#         ax.set_title(title + "\n" + f"hist abstract = {formula}")
#         ax.legend(fontsize=7, frameon=False, loc="best")
#         fig.tight_layout()
#         savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_abstract_hist_overlay_{suff}.pdf")
#         plt.close(fig)

#         ncols = min(4, len(order))
#         nrows = int(np.ceil(len(order) / ncols))
#         # shared bins from pooled data
#         all_vals = d["abstract_score"].dropna().values
#         if len(all_vals) > 0:
#             bins = np.linspace(np.nanpercentile(all_vals, 1),
#                                np.nanpercentile(all_vals, 99), 20)
#             fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.6 * nrows),
#                                      sharex=True, sharey=True, squeeze=False)
#             for ax, br in zip(axes.flat, order):
#                 vals = d.loc[d["bregion"] == br, "abstract_score"].dropna().values
#                 ax.hist(vals, bins=bins, color=map_bregion_to_color.get(br, "gray"),
#                         alpha=0.75, edgecolor="k", linewidth=0.3)
#                 ax.axvline(0, color="k", ls="--", lw=0.8)
#                 if len(vals):
#                     ax.axvline(np.mean(vals), color="k", lw=1.2)
#                 ax.set_title(f"{br} (n={len(vals)})",
#                              color=map_bregion_to_color.get(br, "k"), fontsize=9)
#                 ax.set_xlabel("abstract_score"); ax.set_ylabel("count")
#             for ax in axes.flat[len(order):]:
#                 ax.axis("off")
#             fig.suptitle(title + "\n" + f"hist abstract = {formula}", y=1.02)
#             fig.tight_layout()
#             savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_abstract_hist_by_bregion_{suff}.pdf")
#             plt.close(fig)


# def _effects_by_bregion_with_sig(df, title, path_suffix):
#     """
#     For each bregion, plot each effect variable; color dots by individual significance.
#     """
#     df = df.copy()
#     effects = [("eff_crg", "sig_crg", "crg")]
#     if np.isfinite(df["eff_epoch"]).any():
#         effects.append(("eff_epoch", "sig_epoch", "epoch"))
#     effects.append(("eff_interaction", "sig_interaction", "interaction"))

#     rows = []
#     for _, r in df.iterrows():
#         for col, sigcol, lab in effects:
#             rows.append({
#                 "bregion": r["bregion"], "chan": r["chan"],
#                 "effect": lab, "value": r[col],
#                 "significant": bool(r.get(sigcol, False)),
#             })
#     dfl = pd.DataFrame(rows).dropna(subset=["value"])
#     order_br = _bregion_order(df)
#     order_eff = [e[2] for e in effects]
#     pal_sig = {True: "crimson", False: "0.65"}

#     fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(order_br) * len(order_eff) / 2), 4.5))
#     # dodged strip by effect within bregion
#     sns.stripplot(data=dfl, x="bregion", y="value", hue="significant",
#                   order=order_br, palette=pal_sig, dodge=True,
#                   ax=ax, alpha=0.7, size=3.5, jitter=0.25)
#     # overlay means per (bregion, effect) as points with different markers — use catplot style via point
#     # Better: facet by effect
#     plt.close(fig)

#     g = sns.catplot(
#         data=dfl, x="bregion", y="value", col="effect", col_order=order_eff,
#         hue="significant", palette=pal_sig, kind="strip",
#         order=order_br, height=3.6, aspect=0.9, alpha=0.75, size=3.5,
#         legend_out=True,
#     )
#     for ax in g.axes.flat:
#         ax.axhline(0, color="gray", ls="--", lw=0.8)
#         ax.tick_params(axis="x", rotation=45)
#         # box overlay without fliers for scale
#         brs = order_br
#         # draw boxplot underneath via twin? skip — use ylim from percentiles
#     q1, q99 = np.nanpercentile(dfl["value"], [1, 99])
#     pad = 0.05 * max(q99 - q1, 0.05)
#     for ax in g.axes.flat:
#         ax.set_ylim(q1 - pad, q99 + pad)
#     g.fig.suptitle(title + f"\ncolor = p < {alpha_sig}", y=1.03)
#     g.fig.tight_layout()
#     savefig(g.fig, f"{SAVEDIR_ENC}/{path_suffix}_effects_by_bregion_sig.pdf")

#     # also box version
#     g2 = sns.catplot(
#         data=dfl, x="bregion", y="value", col="effect", col_order=order_eff,
#         kind="box", order=order_br, height=3.6, aspect=0.9,
#         showfliers=False, color="lightgray",
#     )
#     # overlay sig/nonsig strip
#     for ax, eff in zip(g2.axes.flat, order_eff):
#         dsub = dfl[dfl["effect"] == eff]
#         sns.stripplot(data=dsub, x="bregion", y="value", hue="significant",
#                       order=order_br, palette=pal_sig, ax=ax,
#                       alpha=0.65, size=3, jitter=0.2, legend=(eff == order_eff[0]))
#         ax.axhline(0, color="gray", ls="--", lw=0.8)
#         ax.tick_params(axis="x", rotation=45)
#         ax.set_ylim(q1 - pad, q99 + pad)
#     g2.fig.suptitle(title + f" [box + strip, color=sig]", y=1.03)
#     g2.fig.tight_layout()
#     savefig(g2.fig, f"{SAVEDIR_ENC}/{path_suffix}_effects_by_bregion_sig_box.pdf")
#     plt.close("all")


# def _plot_timecourse_by_bregion(df_tc, title, path_suffix, SCORE, twind):
#     """(ii) effects vs time: combined + one subplot per bregion overlaying omegas + crg-interaction."""
#     effects = [("eff_crg", "crg", "C0"), ("eff_interaction", "interaction", "C2")]
#     if np.isfinite(df_tc["eff_epoch"]).any():
#         effects.insert(1, ("eff_epoch", "epoch", "C1"))
#     bregs = _bregion_order(df_tc)

#     # --- existing: one panel per effect, curves = bregions ---
#     fig, axes = plt.subplots(1, len(effects), figsize=(4 * len(effects), 3.5), sharex=True, sharey=True)
#     if len(effects) == 1:
#         axes = [axes]
#     for ax, (col, lab, _) in zip(axes, effects):
#         for br in bregs:
#             d = df_tc[df_tc["bregion"] == br]
#             g = d.groupby("time")[col].agg(["mean", "sem", "count"]).reset_index()
#             g = g[g["count"] >= 2]
#             c = map_bregion_to_color.get(br, "gray")
#             ax.plot(g["time"], g["mean"], color=c, label=br, lw=1.8)
#             ax.fill_between(g["time"], g["mean"] - g["sem"], g["mean"] + g["sem"],
#                             color=c, alpha=0.2, linewidth=0)
#         ax.axvline(0, color="k", ls="--", alpha=0.4)
#         ax.axhline(0, color="gray", lw=0.5)
#         for t in twind:
#             ax.axvline(t, color="gray", ls=":", alpha=0.5)
#         ax.set_title(f"{SCORE} {lab}")
#         ax.set_xlabel("time (s)"); ax.set_ylabel(SCORE)
#     axes[0].legend(fontsize=7, frameon=False, loc="best")
#     fig.suptitle(title, y=1.02)
#     fig.tight_layout()
#     savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_timecourse_by_bregion.pdf")

#     # --- (1) one subplot per bregion, overlay three omegas ---
#     ncols = min(4, len(bregs))
#     nrows = int(np.ceil(len(bregs) / ncols))
#     fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.8 * nrows),
#                              sharex=True, sharey=True, squeeze=False)
#     for ax, br in zip(axes.flat, bregs):
#         d = df_tc[df_tc["bregion"] == br]
#         for col, lab, c in effects:
#             g = d.groupby("time")[col].agg(["mean", "sem", "count"]).reset_index()
#             g = g[g["count"] >= 2]
#             ax.plot(g["time"], g["mean"], color=c, label=lab, lw=1.6)
#             ax.fill_between(g["time"], g["mean"] - g["sem"], g["mean"] + g["sem"],
#                             color=c, alpha=0.18, linewidth=0)
#         ax.axvline(0, color="k", ls="--", alpha=0.35)
#         ax.axhline(0, color="gray", lw=0.5)
#         ax.set_title(br, color=map_bregion_to_color.get(br, "k"), fontsize=10)
#         ax.set_xlabel("time"); ax.set_ylabel(SCORE)
#     axes.flat[0].legend(fontsize=7, frameon=False)
#     for ax in axes.flat[len(bregs):]:
#         ax.axis("off")
#     fig.suptitle(title + " — per bregion overlay", y=1.01)
#     fig.tight_layout()
#     savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_timecourse_overlay_per_bregion.pdf")

#     # --- (2) abstract timecourses: both definitions ---
#     df_tc = df_tc.copy()
#     df_tc["is_preSMA"] = np.where(df_tc["bregion"] == "preSMA", "preSMA", "other")
#     abstract_versions = [
#         ("eff_abstract_crg_minus_int",
#          lambda d: d["eff_crg"] - d["eff_interaction"],
#          f"{SCORE} crg - interaction",
#          "crg_minus_int"),
#         ("eff_abstract_crg_minus_epoch_int",
#          lambda d: d["eff_crg"] - (d["eff_epoch"].fillna(0.0) + d["eff_interaction"]),
#          f"{SCORE} crg - (epoch + interaction)",
#          "crg_minus_epoch_int"),
#     ]
#     for col, fn, ylab, suff in abstract_versions:
#         df_tc[col] = fn(df_tc)

#         fig, ax = plt.subplots(figsize=(6, 3.5))
#         for br in bregs:
#             d = df_tc[df_tc["bregion"] == br]
#             g = d.groupby("time")[col].agg(["mean", "sem", "count"]).reset_index()
#             g = g[g["count"] >= 2]
#             c = map_bregion_to_color.get(br, "gray")
#             ax.plot(g["time"], g["mean"], color=c, label=br, lw=1.8)
#             ax.fill_between(g["time"], g["mean"] - g["sem"], g["mean"] + g["sem"],
#                             color=c, alpha=0.2, linewidth=0)
#         ax.axvline(0, color="k", ls="--", alpha=0.4)
#         ax.axhline(0, color="gray", lw=0.5)
#         for t in twind:
#             ax.axvline(t, color="gray", ls=":", alpha=0.5)
#         ax.set_xlabel("time (s)")
#         ax.set_ylabel(ylab)
#         ax.set_title(title + " -- abstract (" + ylab + ")")
#         ax.legend(fontsize=7, frameon=False)
#         fig.tight_layout()
#         savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_timecourse_abstract_{suff}.pdf")

#         fig, ax = plt.subplots(figsize=(5.5, 3.5))
#         for grp, c in [("preSMA", map_bregion_to_color.get("preSMA", "r")), ("other", "0.45")]:
#             d = df_tc[df_tc["is_preSMA"] == grp]
#             g = d.groupby("time")[col].agg(["mean", "sem"]).reset_index()
#             ax.plot(g["time"], g["mean"], color=c, label=grp, lw=2)
#             ax.fill_between(g["time"], g["mean"] - g["sem"], g["mean"] + g["sem"],
#                             color=c, alpha=0.25, linewidth=0)
#         ax.axvline(0, color="k", ls="--", alpha=0.4)
#         ax.axhline(0, color="gray", lw=0.5)
#         ax.set_xlabel("time (s)"); ax.set_ylabel(ylab)
#         ax.set_title(title + " -- abstract (" + ylab + "), preSMA vs other")
#         ax.legend(frameon=False)
#         fig.tight_layout()
#         savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_timecourse_abstract_{suff}_preSMA_vs_other.pdf")
#     plt.close("all")


# def _make_all_summary_plots(df, tag, title_prefix):
#     # crg vs epoch colored by interaction (if epoch present)
#     if np.isfinite(df["eff_epoch"]).any():
#         _scatter_panels(df, "eff_crg", "eff_epoch", "eff_interaction",
#                         f"{title_prefix}: crg vs epoch (color=interaction)",
#                         f"{tag}_crg_vs_epoch")
#         _kde_bregion(df, "eff_crg", "eff_epoch",
#                      f"{title_prefix}: KDE crg vs epoch",
#                      f"{tag}_crg_vs_epoch")
#     # (3) interaction vs crg, colored by epoch
#     if np.isfinite(df["eff_epoch"]).any():
#         _scatter_panels(df, "eff_crg", "eff_interaction", "eff_epoch",
#                         f"{title_prefix}: interaction vs crg (color=epoch)",
#                         f"{tag}_interaction_vs_crg", color_label="epoch")
#     else:
#         # nested model: no epoch main effect to color by
#         df = df.copy()
#         df["_nocolor"] = np.nan
#         _scatter_panels(df, "eff_crg", "eff_interaction", "_nocolor",
#                         f"{title_prefix}: interaction vs crg",
#                         f"{tag}_interaction_vs_crg", color_label="")
#     _kde_bregion(df, "eff_crg", "eff_interaction",
#                  f"{title_prefix}: KDE interaction vs crg",
#                  f"{tag}_interaction_vs_crg")

#     _abstract_box_by_bregion(df, f"{title_prefix}: abstract by bregion", f"{tag}")
#     _effects_by_bregion_with_sig(df, f"{title_prefix}: each effect by bregion", f"{tag}")


# def run_encoding_summary_plots(DF_SCALAR, DF_TC, DF_TC_MEAN, model_mode, SCORE, twind, title_tag=None,
#                                do_example_fr=True):
#     """Run all encoding summary plots into SAVEDIR_ENC.
#     title_tag: e.g. 'Diego-240827' or 'Diego-MULT' (defaults to animal-date).
#     """
#     if title_tag is None:
#         title_tag = f"{animal}-{date}"
#     # (i) scalar plots skipped
#     # (ii) timecourse
#     _plot_timecourse_by_bregion(DF_TC, f"Timecourse [{model_mode}] {title_tag}", f"tc_{SCORE}", SCORE, twind)
#     # (iii) mean-over-timecourse
#     _make_all_summary_plots(DF_TC_MEAN, f"tcmean_{SCORE}",
#                             f"Mean-over-timecourse [{twind}] {title_tag}")
#     print("Saved to", SAVEDIR_ENC)
#     display(DF_SCALAR.groupby("bregion")[["eff_crg", "eff_epoch", "eff_interaction"]].agg(["mean", "median", "count"]))
#     if do_example_fr:
#         for _abs_ver in ["crg_minus_int", "crg_minus_epoch_int"]:
#             plot_example_units_fr_grid(
#                 DF_TC_MEAN, n_examples=N_EXAMPLE_UNITS, abstract_version=_abs_ver,
#                 path_suffix=f"tcmean_{SCORE}_example_fr")


# ############################
# # (iv) Example units FR grid: rows=bregion, cols=abstractness quantile
# ############################
# from pythonlib.tools.plottools import color_make_map_discrete_labels
# from scipy import stats as spstats

# def _sample_units_uniform_abstract(df, n, version="crg_minus_int"):
#     """Uniformly sample n units from least to most abstract within a bregion df."""
#     d = df.copy()
#     d["abstract_score"] = _abstract_score_series(d, version)
#     d = d.dropna(subset=["abstract_score"]).sort_values("abstract_score").reset_index(drop=True)
#     if len(d) == 0:
#         return d
#     n_take = min(n, len(d))
#     idxs = np.round(np.linspace(0, len(d) - 1, n_take)).astype(int)
#     # unique, preserve order
#     seen, keep = set(), []
#     for i in idxs:
#         if i not in seen:
#             seen.add(i)
#             keep.append(i)
#     # fill if dedupe shortened
#     if len(keep) < n_take:
#         for i in range(len(d)):
#             if i not in seen:
#                 keep.append(i)
#                 seen.add(i)
#             if len(keep) >= n_take:
#                 break
#         keep = sorted(keep)[:n_take]
#     return d.iloc[keep].reset_index(drop=True)


# def _resolve_chan_in_pa(pa, chan):
#     """Match chan to pa.Chans (int/float/str mismatches are common after pickle)."""
#     chans = list(pa.Chans)
#     if chan in chans:
#         return chan
#     # try int/float coercion
#     for cast in (int, float, str):
#         try:
#             c2 = cast(chan)
#         except Exception:
#             continue
#         if c2 in chans:
#             return c2
#         # float 1000.0 vs int 1000
#         for ch in chans:
#             try:
#                 if float(ch) == float(chan):
#                     return ch
#             except Exception:
#                 pass
#     raise KeyError(f"chan={chan!r} not in pa.Chans (n={len(chans)}; e.g. {chans[:5]})")


# def _plot_fr_crg_color_epoch_marker(ax, pa, chan, crg_var="chunk_rank_global", epoch_var="epoch",
#                                     dict_crg_color=None, dict_epoch_marker=None, dict_epoch_ls=None):
#     """Mean+/-SEM FR; color by crg, marker+linestyle by epoch."""
#     chan = _resolve_chan_in_pa(pa, chan)
#     pa_chan = pa.slice_by_dim_values_wrapper("chans", [chan])
#     dflab = pa_chan.Xlabels["trials"]
#     X = np.asarray(pa_chan.X[0])  # (trials, times)
#     times = np.asarray(pa_chan.Times)

#     def _sort_key(v):
#         try:
#             return (0, float(v))
#         except Exception:
#             return (1, str(v))

#     crg_levels = sorted(dflab[crg_var].unique().tolist(), key=_sort_key)
#     epoch_levels = sorted(dflab[epoch_var].unique().tolist(), key=lambda x: str(x))

#     markers = ["o", "s", "^", "D", "v", "P"]
#     linestyles = ["-", "--", ":", "-."]
#     if dict_crg_color is None:
#         dict_crg_color, _, _ = color_make_map_discrete_labels(crg_levels)
#     else:
#         # extend map if this unit has new crg levels
#         missing = [lev for lev in crg_levels if lev not in dict_crg_color]
#         if missing:
#             extra, _, _ = color_make_map_discrete_labels(missing)
#             dict_crg_color = {**dict_crg_color, **extra}
#     if dict_epoch_marker is None:
#         dict_epoch_marker = {}
#     if dict_epoch_ls is None:
#         dict_epoch_ls = {}
#     for i, e in enumerate(epoch_levels):
#         if e not in dict_epoch_marker:
#             dict_epoch_marker[e] = markers[len(dict_epoch_marker) % len(markers)]
#         if e not in dict_epoch_ls:
#             dict_epoch_ls[e] = linestyles[len(dict_epoch_ls) % len(linestyles)]

#     markevery = max(1, len(times) // 10)
#     n_plotted = 0
#     for crg in crg_levels:
#         for ep in epoch_levels:
#             mask = (dflab[crg_var].astype(object).values == crg) & (
#                 dflab[epoch_var].astype(object).values == ep)
#             if int(np.sum(mask)) < 2:
#                 continue
#             Y = X[mask, :]
#             mu = np.nanmean(Y, axis=0)
#             sem = spstats.sem(Y, axis=0, nan_policy="omit")
#             c = dict_crg_color[crg]
#             ax.plot(times, mu, color=c, ls=dict_epoch_ls[ep], lw=1.0,
#                     marker=dict_epoch_marker[ep], markevery=markevery, markersize=2.2,
#                     markerfacecolor=c, markeredgewidth=0)
#             ax.fill_between(times, mu - sem, mu + sem, color=c, alpha=0.12, linewidth=0)
#             n_plotted += 1
#     if n_plotted == 0:
#         raise RuntimeError(f"no (crg,epoch) groups with >=2 trials for chan={chan}")
#     ax.axvline(0, color="k", ls="--", lw=0.4, alpha=0.45)
#     return dict_crg_color, dict_epoch_marker, dict_epoch_ls, crg_levels, epoch_levels


# def plot_example_units_fr_grid(df_units, n_examples=None, abstract_version="crg_minus_int",
#                                path_suffix="examples_fr"):
#     """
#     Rows = bregion, cols = units uniformly spanning least→most abstract.
#     Tight axes (no gaps). Color=crg, marker/ls=epoch.
#     """
#     if n_examples is None:
#         n_examples = N_EXAMPLE_UNITS if "N_EXAMPLE_UNITS" in dir() else 6

#     bregs = _bregion_order(df_units)
#     nrows, ncols = len(bregs), n_examples
#     # compact panels
#     fig_w = max(6.0, 1.15 * ncols)
#     fig_h = max(5.0, 1.05 * nrows)
#     fig, axes = plt.subplots(
#         nrows, ncols, figsize=(fig_w, fig_h),
#         sharex=True, sharey="row", squeeze=False,
#         gridspec_kw={"wspace": 0.0, "hspace": 0.0},
#     )

#     # global color/marker maps from first available region
#     dict_crg_color = None
#     dict_epoch_marker = None
#     dict_epoch_ls = None
#     crg_levels_global, epoch_levels_global = None, None

#     # Cache DFallpa / PA by (animal, date[, bregion]) so MULT pooling works
#     dfallpa_cache = {}
#     pa_cache = {}

#     def _get_pa_for_unit(animal_u, date_u, bregion):
#         key_pa = (animal_u, date_u, bregion)
#         if key_pa in pa_cache:
#             return pa_cache[key_pa]
#         key_df = (animal_u, date_u)
#         if key_df not in dfallpa_cache:
#             from neuralmonkey.classes.population_mult import (
#                 load_handsaved_wrapper, dfpa_concat_bregion_to_combined_bregion,
#                 dfpa_concatbregion_preprocess_wrapper,
#             )
#             print(f"  loading DFallpa for FR examples: {animal_u}-{date_u}")
#             DFallpa_u = load_handsaved_wrapper(
#                 animal_u, date_u, version="stroke", combine_areas=False,
#                 question="RULE_ANBMCK_STROKE")
#             DFallpa_u = dfpa_concat_bregion_to_combined_bregion(DFallpa_u)
#             dfpa_concatbregion_preprocess_wrapper(
#                 DFallpa_u, animal_u, date_u, fr_mean_subtract_method="raw_fr")
#             dfallpa_cache[key_df] = DFallpa_u
#         try:
#             pa_u = _extract_pa(dfallpa_cache[key_df], bregion, apply_grammar_preprocessing=True)
#         except Exception as e:
#             print(f"skip FR examples for {animal_u}-{date_u}-{bregion}: {e}")
#             pa_u = None
#         pa_cache[key_pa] = pa_u
#         return pa_u

#     for ri, br in enumerate(bregs):
#         dbr = df_units[df_units["bregion"] == br]
#         dex = _sample_units_uniform_abstract(dbr, n_examples, version=abstract_version)

#         for ci in range(ncols):
#             ax = axes[ri, ci]
#             if ci >= len(dex):
#                 ax.axis("off")
#                 continue
#             row = dex.iloc[ci]
#             chan = row["chan"]
#             animal_u = row["animal"] if "animal" in row and pd.notna(row["animal"]) else animal
#             date_u = row["date"] if "date" in row and pd.notna(row["date"]) else date
#             a_score = float(row["abstract_score"])
#             pa = _get_pa_for_unit(animal_u, date_u, br)
#             if pa is None:
#                 ax.axis("off")
#                 continue
#             try:
#                 dict_crg_color, dict_epoch_marker, dict_epoch_ls, crgs, eps = _plot_fr_crg_color_epoch_marker(
#                     ax, pa, chan,
#                     dict_crg_color=dict_crg_color,
#                     dict_epoch_marker=dict_epoch_marker,
#                     dict_epoch_ls=dict_epoch_ls,
#                 )
#                 if crg_levels_global is None:
#                     crg_levels_global, epoch_levels_global = crgs, eps
#             except Exception as e:
#                 import traceback
#                 print(f"[example FR FAIL] {br} chan={chan}: {type(e).__name__}: {e}")
#                 traceback.print_exc()
#                 ax.text(0.5, 0.5, f"FAIL\n{type(e).__name__}", transform=ax.transAxes,
#                         ha="center", va="center", fontsize=7, color="r")
#             # compact annotation
#             ax.text(0.02, 0.98, f"{date_u}|{chan}\na={a_score:.2f}", transform=ax.transAxes,
#                     ha="left", va="top", fontsize=6, color="k")
#             if ci == 0:
#                 ax.set_ylabel(br, fontsize=8, color=map_bregion_to_color.get(br, "k"))
#             else:
#                 ax.set_ylabel("")
#             if ri == nrows - 1:
#                 ax.set_xlabel("time", fontsize=7)
#             ax.tick_params(labelsize=6, length=2)
#             for spine in ax.spines.values():
#                 spine.set_linewidth(0.5)

#     # column headers: abstractness rank
#     for ci in range(ncols):
#         lab = "least" if ci == 0 else ("most" if ci == ncols - 1 else "")
#         if lab:
#             axes[0, ci].set_title(lab, fontsize=8, pad=2)

#     # shared legend
#     from matplotlib.lines import Line2D
#     handles = []
#     if dict_crg_color is not None:
#         for crg, c in dict_crg_color.items():
#             handles.append(Line2D([0], [0], color=c, lw=2, label=f"crg={crg}"))
#     if dict_epoch_marker is not None:
#         for ep, mk in dict_epoch_marker.items():
#             handles.append(Line2D([0], [0], color="k", marker=mk,
#                                   ls=dict_epoch_ls.get(ep, "-"), lw=1.2,
#                                   label=f"epoch={ep}", markersize=5))
#     if handles:
#         fig.legend(handles=handles, loc="upper center", ncol=min(6, len(handles)),
#                    fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.02))

#     fig.suptitle(
#         f"Example FR  [{abstract_version}]  {animal}-{date}  (color=crg, marker=epoch)",
#         y=1.04, fontsize=10)
#     # keep zero gaps
#     fig.subplots_adjust(wspace=0.0, hspace=0.0)
#     savefig(fig, f"{SAVEDIR_ENC}/{path_suffix}_{abstract_version}.pdf")
#     plt.close(fig)
#     return fig


