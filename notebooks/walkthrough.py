# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "marimo>=0.25.2",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import contextlib
    import io
    import sys
    from pathlib import Path
    from unittest.mock import patch

    import marimo as mo
    import matplotlib.pyplot as plt

    # The package sits one folder up; this makes the notebook work without installing it.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import beam_stress_sim as sim

    return contextlib, io, mo, patch, plt, sim


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beam stress analysis

    This notebook walks a shaft case through each stage of the `beam_stress_sim` package: loads,
    reactions, internal loads, deflection, stress and, when the case asks for it, fatigue.
    All the calculation happens in that package. This notebook only displays its results,
    so the numbers here are the ones the command line report prints.

    Pick a case below and everything updates. If nothing appears when you first open the
    notebook, click the run button at the bottom right.
    """)
    return


@app.cell
def _(mo, sim):
    _case_files = sorted(sim.CASES_DIR.glob("*.toml"))
    case_picker = mo.ui.dropdown(
        options={path.name: path for path in _case_files},
        value=sim.DEFAULT_CASE.name,
        allow_select_none=False,
        label="Case file",
    )
    case_picker
    return (case_picker,)


@app.cell
def _(case_picker, contextlib, io, patch, plt, sim):
    # solve_case runs every solver stage, and print_report / plot_case are the same
    # calls the command line makes, so the numbers and figures here match it.
    # plt.show is replaced so each finished figure is kept instead of opening a window.
    #
    # matplotlib's state is per process and `marimo run` serves every viewer from one
    # process, so viewers running this cell at the same moment can collide.
    _figures = []
    _stdout = io.StringIO()
    case = sim.load_case(case_picker.value)
    solution = sim.solve_case(case)
    with contextlib.redirect_stdout(_stdout):
        sim.print_report(solution)
    with patch.object(plt, "show", lambda: _figures.append(plt.gcf())):
        sim.plot_case(solution)
    report_text = _stdout.getvalue()
    x_arr, stresses, fos_msst = solution.x, solution.stresses, solution.fos_msst
    critical_idx, fatigue, bearings = solution.critical_idx, solution.fatigue, solution.bearings
    keys, gears, design = solution.keys, solution.gears, solution.design

    figures = dict(zip(sim.figure_names(solution), _figures))
    return (
        bearings,
        case,
        critical_idx,
        design,
        fatigue,
        figures,
        fos_msst,
        gears,
        keys,
        report_text,
        stresses,
        x_arr,
    )


@app.cell
def _(case, sim):
    units = sim.ReportUnits(case["unit_system"])

    def quantity(value, kind):
        """A value with its unit, in the case's unit system, safe to use in Markdown."""
        return f"{units.number(value, kind)} {units.labels[kind]}".replace("*", "·")

    return (quantity,)


@app.cell(hide_code=True)
def _(case, critical_idx, fatigue, fos_msst, mo, quantity, sim, x_arr):
    _target = case["target_factor_of_safety"]
    _rows = [
        ("Unit system", case["unit_system"]),
        ("Beam length", quantity(case["length"], "length")),
        ("Shaft segments", len(case["geometry"])),
        ("Supports", len(case["supports"])),
        ("Applied loads", len(case["loads"])),
        ("Target factor of safety", sim.format_number(_target)),
        (
            "Minimum static factor of safety",
            f"{sim.format_number(fos_msst[critical_idx])} "
            f"at x = {quantity(x_arr[critical_idx], 'length')}",
        ),
    ]
    if fatigue is not None:
        _idx = fatigue["critical_idx"]
        _rows.append((
            "Minimum fatigue factor of safety",
            f"{sim.format_number(fatigue['fos_fatigue'][_idx])} "
            f"at x = {quantity(x_arr[_idx], 'length')}",
        ))
    _table = "\n".join(f"| {_name} | {_value} |" for _name, _value in _rows)
    mo.md(f"""
    ## Results at a glance

    | Quantity | Value |
    |---|---|
    {_table}
    """)
    return


@app.cell
def _(mo, report_text):
    mo.accordion({"Full text report": mo.plain_text(report_text)})
    return


@app.cell(hide_code=True)
def _(design, mo):
    mo.stop(design is None)
    mo.md(r"""
    ## The as-designed shaft

    This case has a `[shaft_design]` section, so the diameters in its `[[geometry]]` are
    only a starting layout. The solver sizes the shaft before anything else:

    1. Each section is classed as a **bearing seat**, a **gear seat** or **free**, from
       where the supports and gears sit (or from a section's own `fit`).
    2. The layout is analyzed and each section's required diameter is read off: the
       largest of the static and fatigue requirements among its stations.
    3. Each section is rounded **up** to a standard size, bearing seats to bearing bores
       and the rest to preferred diameters. Every shoulder in the layout is kept, and a
       shoulder that locates a bearing or gear is at least `min_shoulder_ratio` tall.
    4. New diameters change the stress concentration and size factors, so the shaft is
       analyzed again, and the loop repeats until no section has to grow.

    Bearing and gear seats get a tolerance class and the rest the general tolerance.
    Every stage below analyzes this as-designed shaft, not the layout.
    """)
    return


@app.cell(hide_code=True)
def _(case, design, mo, quantity, sim):
    mo.stop(design is None)
    _scale = sim.ReportUnits(case["unit_system"]).scales["diameter"]
    _places = 4 if case["unit_system"] == "Imperial" else 3
    _rows = "\n".join(
        f"| {_n} | {quantity(_s['start'], 'length')} | {quantity(_s['end'], 'length')} | {_s['fit']} "
        f"| {quantity(_s['layout_diameter'], 'diameter')} | {quantity(_s['required_diameter'], 'diameter')} "
        f"| **{quantity(_s['diameter'], 'diameter')}** | {_s['tolerance']} "
        f"| {_s['upper'] / _scale:+.{_places}f} / {_s['lower'] / _scale:+.{_places}f} "
        f"| {sim.format_number(_s['fos']) if _s['fos'] < 1000 else '> 1000'} |"
        for _n, _s in enumerate(design.sections, start=1)
    )
    _warnings = "\n".join(f"- **Warning:** {_w}" for _w in design.warnings)
    mo.md(f"""
    Sized in {design.iterations} pass{"es" if design.iterations != 1 else ""} to
    {design.standard} standard sizes.

    | # | From | To | Fit | Layout d | Required d | Design d | Tolerance | Limits | Min FOS |
    |---|---|---|---|---|---|---|---|---|---|
    {_rows}

    {_warnings}
    """)
    return


@app.cell
def _(design, figures, mo):
    mo.stop(design is None)
    figures["design_print"]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The model

    The shaft is a line along $x$ made of round segments, each with its own diameter. For
    each segment the solver computes

    $$I = \frac{\pi d^4}{64}, \qquad J = \frac{\pi d^4}{32}, \qquad
      A = \frac{\pi d^2}{4}, \qquad c = \frac{d}{2}$$

    Stations are evenly spaced along the shaft, plus one at every stress raiser so that
    shoulders are always evaluated.

    A spur gear is converted to forces on the centerline. Its power $P$ (W) and speed $N$
    (RPM) come from the driving gear, and with pitch diameter $d$ and pressure angle
    $\phi$:

    $$W_t = \frac{60 P}{\pi d N}, \qquad W_r = W_t \tan\phi, \qquad
      M_x = \pm W_t \frac{d}{2}$$

    $M_x$ is positive at the driving gear and negative at a driven gear. In the preview,
    $x$ is to scale but gears are schematic symbols.
    """)
    return


@app.cell
def _(figures):
    figures["preview"]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Reactions

    Bearings react $F_y$ and $F_z$. A fixed support reacts all six components. The
    unknowns come from global equilibrium, with moments taken about $x = 0$:

    $$\sum F_x = \sum F_y = \sum F_z = 0, \qquad \sum M_x = 0$$

    $$\sum \left(M_y - F_z x\right) = 0, \qquad \sum \left(M_z + F_y x\right) = 0$$

    The solver rejects statically indeterminate or unstable support layouts, then checks
    these residuals again before reporting. The values are under **SUPPORT REACTIONS** in
    the text report.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Internal loads

    With the reactions known, every force and couple is a point load at some position
    $a$, and singularity functions sum them along the shaft. $\langle x-a\rangle^n$ is
    $(x-a)^n$ for $x \ge a$ and zero before it:

    $$V_y = \sum F_y \langle x-a\rangle^0, \qquad V_z = \sum F_z \langle x-a\rangle^0$$

    $$M_z = \sum F_y \langle x-a\rangle^1 - \sum M_{z} \langle x-a\rangle^0, \qquad
      M_y = \sum F_z \langle x-a\rangle^1 + \sum M_{y} \langle x-a\rangle^0$$

    $$T = \sum M_x \langle x-a\rangle^0, \qquad N = \sum F_x \langle x-a\rangle^0$$

    Shear steps at each point load, and moment changes slope there. The red dashed line
    marks the critical section from stage 5.
    """)
    return


@app.cell
def _(figures):
    figures["loads"]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Slope and deflection

    Slope and deflection come from integrating curvature twice with the trapezoid rule,
    using the local $I$ so that diameter steps count. For the $y$ direction (the $z$
    direction uses $M_y$ the same way):

    $$\theta_y(x) = \int_0^x \frac{M_z}{E I}\,dx + C_1, \qquad
      \delta_y(x) = \int_0^x \theta_y\,dx + C_2$$

    The constants come from the supports: $\delta = 0$ at every support, and also
    $\theta = 0$ at a fixed support. This is Euler-Bernoulli bending, so shear deflection
    isn't included.
    """)
    return


@app.cell
def _(figures):
    figures["deflection"]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Stress and the critical section

    At the outer fiber of each station, with resultant bending
    $M = \sqrt{M_y^2 + M_z^2}$:

    $$\sigma = \frac{M c}{I} + \frac{N}{A}, \qquad \tau = \frac{T c}{J}, \qquad
      \sigma_{vm} = \sqrt{\sigma^2 + 3\tau^2}$$

    The **critical section** is the station with the lowest factor of safety under the
    maximum shear stress (Tresca) theory. The stresses are nominal here, with no stress
    concentration:

    $$n = \frac{S_y}{2\tau_{max}}, \qquad \tau_{max} = \sqrt{\left(\frac{\sigma}{2}\right)^2 + \tau^2}$$

    The report sizes the shaft from the same theory, ignoring axial load:

    $$d_{req} = \left(\frac{32 n}{\pi S_y}\sqrt{M^2 + T^2}\right)^{1/3}$$
    """)
    return


@app.cell(hide_code=True)
def _(case, critical_idx, mo, quantity, sim, stresses, x_arr):
    _sigma, _tau, _sigma_vm = stresses
    _diameter = sim.section_at(x_arr[critical_idx], case["geometry"])["diameter"]
    mo.md(f"""
    In this case the critical section is at **x = {quantity(x_arr[critical_idx], "length")}**,
    where d = {quantity(_diameter, "diameter")}. There,
    σ = {quantity(_sigma[critical_idx], "stress")},
    τ = {quantity(_tau[critical_idx], "stress")} and
    σ<sub>vm</sub> = {quantity(_sigma_vm[critical_idx], "stress")}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mohr's circle

    Mohr's circle shows the plane stress state at that outer fiber, with $\sigma_y = 0$:

    $$C = \frac{\sigma}{2}, \qquad R = \sqrt{C^2 + \tau^2} = \tau_{max}, \qquad
      \sigma_{1,2} = C \pm R, \qquad \theta_p = \tfrac{1}{2}\operatorname{atan2}(\tau, C)$$
    """)
    return


@app.cell
def _(figures, mo):
    # Narrower than the page: at full width this tall figure would scroll in its cell.
    mo.as_html(figures["mohr"]).style({"max-width": "580px"})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Static failure envelopes

    The same stress state plotted as the point $(\sigma_1, \sigma_2)$ against two yield
    criteria. The maximum shear stress (MSS, Tresca) theory gives a hexagon and the
    distortion energy (DE, von Mises) theory gives the ellipse that passes through its
    corners:

    $$n_{MSS} = \frac{S_y}{\sigma_{max} - \sigma_{min}}, \qquad
      \sigma_A^2 - \sigma_A\sigma_B + \sigma_B^2 = \left(\frac{S_y}{n_{DE}}\right)^2$$

    Solid envelopes are yield, and dashed ones are shrunk by the target factor of safety.
    The load line runs from the origin through the operating point, so each factor of
    safety is how far the point could move along it before reaching that envelope. A
    shaft in bending and torsion always lands in the fourth quadrant, where MSS is the
    more conservative of the two.
    """)
    return


@app.cell
def _(figures, mo):
    # Narrower than the page: at full width this tall figure would scroll in its cell.
    mo.as_html(figures["static_envelope"]).style({"max-width": "620px"})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cross-section heatmaps

    The heatmaps evaluate the stress across the critical section instead of only at the
    worst fiber. Bending varies linearly across the section and torsional shear grows with
    radius $r = \sqrt{y^2 + z^2}$:

    $$\sigma(y, z) = \frac{N}{A} + \frac{M_z\,y}{I} + \frac{M_y\,z}{I}, \qquad
      \tau(r) = \frac{T r}{J}$$

    The peak von Mises stress sits on the rim, on the line of the resultant bending
    moment. Each panel marks its extreme values: maximum tension and compression for
    $\sigma$, and the maximum for $\tau$ (reached around the whole rim) and $\sigma_{vm}$.
    """)
    return


@app.cell
def _(figures):
    figures["section"]
    return


@app.cell(hide_code=True)
def _(fatigue, mo):
    mo.stop(
        fatigue is None,
        mo.md("""
    ## 6. Fatigue

    This case has no `[fatigue]` section, so the analysis stops at static stress.
    """),
    )
    mo.md(r"""
    ## 6. Fatigue

    A rotating shaft sees fully reversed bending, so static yield isn't the whole story.
    This stage checks for infinite life, following Shigley chapters 6 and 7.

    **Endurance limit.** The specimen limit $S_e'$ is $0.5\,S_{ut}$ up to 1400 MPa and
    700 MPa above that, unless the case sets one. Marin factors for surface, size, load,
    temperature and reliability then reduce it:

    $$S_e = k_a k_b k_c k_d k_e S_e'$$

    **Stress concentration.** Each shoulder gets a $K_t$ from fits to Peterson's charts,
    reduced by the notch sensitivity $q$. The solver applies $K_f$ and $K_{fs}$ only at the
    shoulder stations, which is why the factor of safety dips sharply at those points:

    $$K_f = 1 + q\,(K_t - 1), \qquad K_{fs} = 1 + q_s\,(K_{ts} - 1)$$

    **Alternating and mean stress.** Bending alternates, while axial load and torque are
    steady. $f$ is the case's `torque_alternating_fraction`:

    $$\sigma_a = K_f \frac{32 M}{\pi d^3}, \qquad
      \sigma_m = K_f \frac{4 |N|}{\pi d^2}, \qquad
      \tau_m = K_{fs} \frac{16 |T|}{\pi d^3}, \qquad \tau_a = f\,\tau_m$$

    $$\sigma_a' = \sqrt{\sigma_a^2 + 3\tau_a^2}, \qquad
      \sigma_m' = \sqrt{\sigma_m^2 + 3\tau_m^2}$$
    """)
    return


@app.cell(hide_code=True)
def _(case, fatigue, mo, quantity, sim, x_arr):
    mo.stop(fatigue is None)
    _idx = fatigue["critical_idx"]
    _name = sim.FATIGUE_CRITERIA[case["fatigue"]["criterion"]]
    mo.md(f"""
    In this case the fatigue critical section is at **x = {quantity(x_arr[_idx], "length")}**
    under the selected {_name} criterion, where
    S<sub>e</sub> = {quantity(fatigue["Se"][_idx], "stress")},
    K<sub>f</sub> = {sim.format_number(fatigue["Kf"][_idx])} and
    n = {sim.format_number(fatigue["fos_fatigue"][_idx])}. It can differ from the static
    critical section because K<sub>f</sub> and the size factor vary along the shaft.
    """)
    return


@app.cell(hide_code=True)
def _(fatigue, mo):
    mo.stop(fatigue is None)
    mo.md(r"""
    ### Factor of safety along the shaft

    The fatigue criteria differ in how they trade alternating stress against mean stress:

    | Criterion | Factor of safety |
    |---|---|
    | Modified Goodman | $\dfrac{1}{n} = \dfrac{\sigma_a'}{S_e} + \dfrac{\sigma_m'}{S_{ut}}$ |
    | Soderberg | $\dfrac{1}{n} = \dfrac{\sigma_a'}{S_e} + \dfrac{\sigma_m'}{S_y}$ |
    | ASME elliptic | $\dfrac{1}{n} = \sqrt{\left(\dfrac{\sigma_a'}{S_e}\right)^2 + \left(\dfrac{\sigma_m'}{S_y}\right)^2}$ |
    | Gerber | $n = \dfrac{2 S_e}{\sigma_a' + \sqrt{\sigma_a'^2 + \left(2 \sigma_m' S_e / S_{ut}\right)^2}}$ |

    The plot also shows first-cycle yield (Langer), using the peak stress with $K_f$
    included:

    $$n_y = \frac{S_y}{\sqrt{(\sigma_a + \sigma_m)^2 + 3(\tau_a + \tau_m)^2}}$$

    Curves are capped at the value on the $y$ axis label, so unloaded stations with an
    infinite factor of safety don't flatten the plot.
    """)
    return


@app.cell
def _(fatigue, figures, mo):
    mo.stop(fatigue is None)
    figures["fatigue_fos"]
    return


@app.cell(hide_code=True)
def _(fatigue, mo):
    mo.stop(fatigue is None)
    mo.md(r"""
    ### Fatigue diagram

    This is the fatigue critical section on mean-alternating axes. Each curve is a failure
    envelope, and the operating point has coordinates $(\sigma_m', \sigma_a')$. The load
    line runs from the origin through that point, so the factor of safety is how far the
    point could move along the line before it reaches the envelope. A point inside an
    envelope has $n > 1$. A point far outside the envelopes is drawn as a red arrow at the
    edge of the plot, and its actual stresses are in the legend.

    The green star shows the same section at the diameter that just meets the target
    factor of safety, with $K_f$ held fixed. $S_e$ changes with diameter through $k_b$, so
    the required diameter is found by bisection.
    """)
    return


@app.cell
def _(fatigue, figures, mo):
    mo.stop(fatigue is None)
    # Narrower than the page: at full width this tall figure would scroll in its cell.
    mo.as_html(figures["fatigue_diagram"]).style({"max-width": "640px"})
    return


@app.cell(hide_code=True)
def _(bearings, mo):
    mo.stop(
        bearings is None,
        mo.md("""
    ## 7. Bearing selection

    This case has no `[bearings]` section, so no bearing ratings are computed.
    """),
    )
    mo.md(r"""
    ## 7. Bearing selection

    Each support of type `bearing` carries the radial load $F_D = \sqrt{F_y^2 + F_z^2}$
    from stage 2. Following Shigley chapter 11, the smallest catalog basic dynamic load
    rating that gives the design life at the design reliability $R_D$ is

    $$C_{10} = a_f F_D \left[
      \frac{x_D}{x_0 + (\theta - x_0)\left(\ln \dfrac{1}{R_D}\right)^{1/b}}
      \right]^{1/a}, \qquad x_D = \frac{L_D}{L_R} = \frac{60\,\mathcal{L}_D\, n_D}{L_R}$$

    $\mathcal{L}_D$ is the design life in hours, $n_D$ the speed in RPM and $L_R$ the
    catalog's rating life in revolutions. $a_f$ is the application factor, $a$ is 3 for
    ball and 10/3 for roller bearings, and $x_0$, $\theta$, $b$ are the manufacturer's
    Weibull parameters. Choose a bearing whose catalog $C_{10}$ is at least this value.
    """)
    return


@app.cell(hide_code=True)
def _(bearings, case, mo, quantity, sim):
    mo.stop(bearings is None)
    _settings = case["bearings"]
    _rows = "\n".join(
        f"| {quantity(_b['position'], 'length')} | {quantity(_b['radial_load'], 'force')} "
        f"| {quantity(_b['design_load'], 'force')} | **{quantity(_b['C10'], 'force')}** |"
        for _b in bearings["bearings"]
    )
    mo.md(f"""
    For {sim.format_number(_settings["design_life"])} h at
    {sim.format_number(_settings["speed"])} RPM, x<sub>D</sub> =
    {sim.format_number(bearings["x_D"])}. With R<sub>D</sub> =
    {sim.format_number(_settings["reliability"])} per {_settings["type"]} bearing and
    a<sub>f</sub> = {sim.format_number(_settings["application_factor"])}, the rating is
    {sim.format_number(bearings["life_factor"])} times the design load.

    | Bearing at x | Radial load | Design load a<sub>f</sub>F | Minimum C<sub>10</sub> |
    |---|---|---|---|
    {_rows}
    """)
    return


@app.cell(hide_code=True)
def _(keys, mo):
    mo.stop(
        keys is None,
        mo.md("""
    ## 8. Keys

    This case has no `[keys]` section, so no keys are sized.
    """),
    )
    mo.md(r"""
    ## 8. Keys

    Each gear is fixed to the shaft by a parallel key. The key cross-section $w \times h$
    is the standard size for the shaft diameter $d$ at the gear, so only its length is
    designed. The gear torque $T$ acts on the key as a force at the shaft surface:

    $$F = \frac{T}{d/2}$$

    The key can fail by shearing across its width, or by crushing where it bears on the
    side of the keyseat. With factor of safety $n$, and $h_e$ the key height engaged in
    one part (half the key for inch keys):

    $$L_{shear} = \frac{F\,n}{w\,S_{sy}}, \quad S_{sy} = 0.577\,S_y, \qquad
      L_{crush} = \frac{F\,n}{h_e\,S_y}$$

    Crushing uses the weaker of the key and shaft yield strengths. The minimum key length
    is the larger of the two. A key longer than about $1.5\,d$ twists and stops sharing
    load along its length, so those are flagged.
    """)
    return


@app.cell(hide_code=True)
def _(case, keys, mo, quantity, sim):
    mo.stop(keys is None)
    _settings = case["keys"]

    def _length(_row, _name):
        return quantity(_row[_name], "diameter") if _name in _row else "-"

    _rows = "\n".join(
        f"| {quantity(_r['position'], 'length')} | {_r['gear']} | {quantity(_r['diameter'], 'diameter')} "
        f"| {quantity(_r['torque'], 'moment')} | {_r['key']['designation'] if _r['key'] else '-'} "
        f"| {_length(_r, 'L_shear')} | {_length(_r, 'L_crushing')} | **{_length(_r, 'L_required')}** "
        f"| {quantity(_r['L_max'], 'diameter')} | {_r['status']} |"
        for _r in keys["keys"]
    )
    mo.md(f"""
    {_settings["type"].capitalize()} keys in {_settings["standard"]} sizes, with
    S<sub>y</sub> = {quantity(_settings["yield_strength"], "stress")} and
    n = {sim.format_number(_settings["factor_of_safety"])}.

    | Gear at x | Gear | Shaft d | Torque | Key w × h | L shear | L crushing | Minimum length | Maximum length | Status |
    |---|---|---|---|---|---|---|---|---|---|
    {_rows}

    The keyseat is also a stress raiser. The fatigue stage only includes it if the case
    sets `kf` / `kfs` at the gear.
    """)
    return


@app.cell(hide_code=True)
def _(gears, mo):
    mo.stop(
        gears is None,
        mo.md("""
    ## 9. Gears

    This case has no `[gears]` section, so no gears are rated.
    """),
    )
    mo.md(r"""
    ## 9. Gears

    Each gear on the shaft is rated against its mate by the AGMA method (Shigley
    chapter 14), for tooth bending and for surface contact (pitting). With tangential
    load $W_t$, face width $F$, transverse diametral pitch $P_d$ and pinion pitch
    diameter $d_P$:

    $$\sigma = W_t K_o K_v K_s \frac{P_d}{F} \frac{K_m K_B}{J}, \qquad
      S_F = \frac{S_t Y_N / (K_T K_R)}{\sigma}$$

    $$\sigma_c = C_p \sqrt{W_t K_o K_v K_s \frac{K_m}{d_P F} \frac{C_f}{I}}, \qquad
      S_H = \frac{S_c Z_N C_H / (K_T K_R)}{\sigma_c}$$

    The design life enters through the stress-cycle factors $Y_N$ and $Z_N$, with
    $N = 60 \cdot \text{hours} \cdot \text{RPM}$ load cycles. The strengths $S_t$ and
    $S_c$ come from the Brinell hardness for grade 1 through-hardened steel, and $K_R$
    from the reliability. A helical gear uses the transverse pressure angle and shares
    load between teeth, which raises $I$ through the load-sharing ratio $m_N$:

    $$I = \frac{\cos\phi_t \sin\phi_t}{2 m_N} \frac{m_G}{m_G + 1}$$

    Both stresses fall as the face width grows, so the **minimum face width** is the one
    that just meets both safety factor targets. If the case gives a gear a `face_width`,
    that width is rated instead, and the life it reaches at the targets is reported.
    """)
    return


@app.cell(hide_code=True)
def _(gears, mo, quantity, sim):
    mo.stop(gears is None)

    def _value(_g, _key, _kind="diameter"):
        return quantity(_g[_key], _kind) if _key in _g and _g[_key] < float("inf") else "-"

    _rows = "\n".join(
        f"| {quantity(_g['position'], 'length')} | {_g['kind']} {_g['gear']} | {_g['teeth']} / {_g['mate_teeth']} "
        f"| {quantity(_g['Wt'], 'force')} | {_value(_g, 'face_width_required')} "
        f"| **{_value(_g, 'face_width')}** ({'given' if _g['face_width_given'] else 'recommended'}) "
        f"| {_value(_g, 'bending_stress', 'stress')} | {sim.format_number(_g['SF']) if 'SF' in _g else '-'} "
        f"| {_value(_g, 'contact_stress', 'stress')} | {sim.format_number(_g['SH']) if 'SH' in _g else '-'} "
        f"| {_g['status']} |"
        for _g in gears["gears"]
    )
    _note = (
        "J is estimated from a 20° full-depth spur table for at least one gear. Read it from "
        "AGMA 908-B89 or Shigley Figs 14-6 to 14-8 and set `J` on the gear."
        if any(_g["J_estimated"] for _g in gears["gears"]) else ""
    )
    mo.md(f"""
    | Gear at x | Gear | Teeth / mate | W<sub>t</sub> | Minimum face width | Face width used | σ | S<sub>F</sub> | σ<sub>c</sub> | S<sub>H</sub> | Status |
    |---|---|---|---|---|---|---|---|---|---|---|
    {_rows}

    {_note}
    """)
    return


if __name__ == "__main__":
    app.run()
