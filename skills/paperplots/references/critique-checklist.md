# Look at the rendered PNG before calling it done

`pp.save` already prints machine-checkable problems (overlap, size, width,
text on data, Type 3 fonts, missing fonts). This list is what a human
reviewer notices and the checker cannot. Open the PNG and go through it.
Fix, re-render, look again (at most 3 rounds; then report what is left).

## Message
- [ ] In 5 seconds, can you tell what the figure claims? Is that the claim
      the text makes?
- [ ] Does the eye land on the proposed method first?
- [ ] Is the title / caption first sentence a takeaway, not "X vs Y"?

## Honesty
- [ ] Bars and lollipop stems start at zero or at a stated reference (a
      length must mean something; Elo and other interval scales get dots).
- [ ] Bold / colour emphasis never makes a losing number look best.
- [ ] Every band or error bar is explained (std / SEM / CI, n seeds).
- [ ] Axis ranges are not cropped to exaggerate a gap (dots and lines may
      zoom; bars may not).
- [ ] Log scales are labelled as log.

## Readability
- [ ] Every axis has a label with units; ticks are round numbers (k/M/B,
      not 1e9 offsets).
- [ ] Numbers printed on the figure carry only the digits their uncertainty
      supports: a fitted exponent from 6 points gets 2 significant figures
      (−0.049), not 4; P values 2 significant figures.
- [ ] The direction of "better" is clear (↑/↓ cue or caption).
- [ ] Series are distinguishable without colour (line style, marker,
      direct label). Run `scripts/cvd_preview.py` on the PNG and check
      every panel.
- [ ] No legend if direct labels fit; otherwise the legend order matches
      the data order.
- [ ] Nothing crowded: labels have breathing room, no tick label collisions,
      no annotations touching markers.
- [ ] Nothing wasted: no empty bands above or below the data, no axis range
      the data never use (dots, lines and points may zoom; only bars must
      start at zero). If the PNG has blank space, shorten the figure.

## Consistency (multi-figure papers)
- [ ] Same method → same colour/marker in every figure.
- [ ] Same font sizes and line widths in every figure.
- [ ] Panel letters aligned in a row, same size.
- [ ] Shared axes share limits; repeated tick labels removed.

## Finish
- [ ] Width matches the slot it goes into (`pp.save` printed no width warning).
- [ ] PDF for the paper, PNG for slides; script committed next to them.
- [ ] Caption drafted: takeaway, what is plotted, n / error bars.
