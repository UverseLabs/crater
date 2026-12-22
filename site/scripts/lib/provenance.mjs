// A measurement inherits only the dated headings enclosing its selected cell
// or prose match. An unrelated later heading (for example a rejected trial)
// cannot change the date. Undated evidence stays undated.
export function measurementDateAt(text, offset) {
  const headings = [];
  let fence = null;
  let inComment = false;
  for (const rawLine of text.slice(0, offset).split(/\r?\n/)) {
    if (fence) {
      const delimiter = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(rawLine);
      if (delimiter && delimiter[1][0] === fence.marker && delimiter[1].length >= fence.length && !delimiter[2].trim()) fence = null;
      continue;
    }
    let line = '';
    let cursor = 0;
    while (cursor < rawLine.length) {
      if (inComment) {
        const close = rawLine.indexOf('-->', cursor);
        if (close < 0) break;
        inComment = false;
        cursor = close + 3;
      } else {
        const open = rawLine.indexOf('<!--', cursor);
        if (open < 0) {
          line += rawLine.slice(cursor);
          break;
        }
        line += rawLine.slice(cursor, open);
        inComment = true;
        cursor = open + 4;
      }
    }
    const delimiter = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(line);
    if (delimiter && (delimiter[1][0] !== '`' || !delimiter[2].includes('`'))) {
      fence = { marker: delimiter[1][0], length: delimiter[1].length };
      continue;
    }
    const match = /^ {0,3}(#{1,6})\s+([^\r\n]*)/.exec(line);
    if (!match) continue;
    const level = match[1].length;
    headings.length = level - 1;
    headings[level - 1] = match[2];
  }
  for (const heading of headings.reverse()) {
    const dates = [...new Set(heading?.match(/\b20\d\d-\d\d-\d\d\b/g) ?? [])];
    if (dates.length) return dates.length === 1 ? dates[0] : null;
  }
  return null;
}

export function lineOffset(text, line) {
  let offset = 0;
  for (let n = 1; n < line; n++) {
    const end = text.indexOf('\n', offset);
    if (end < 0) return text.length;
    offset = end + 1;
  }
  return offset;
}

export function completeResultLane(lane, residentOutput = 'complete') {
  return lane !== 'resident' || residentOutput === 'complete';
}

/** A size-specific completed operation has its own measurement and source. */
export function measuredResidentLocator(feature, size) {
  const override = feature.completedResident?.[size];
  if (override) {
    if (!override.file || !override.row || !override.col) throw new Error(`${feature.id} ${size}: completed resident measurement needs file, row and column`);
    return override;
  }
  if (feature.residentOutput === 'preparation' || feature.lanes.resident === 'n/a') return null;
  return [].concat(feature.lanes.resident).find(loc => !loc.sizes || loc.sizes.includes(size)) ?? null;
}

export function assertComparableLocator(locator, context) {
  if (locator.comparisonEligible === false) throw new Error(`${context}: ineligible output contract cannot supply a competitor ratio; keep this evidence in the benchmark document`);
  for (const child of [...(locator.product ?? []), ...(locator.fastest ?? [])]) assertComparableLocator(child, context);
}
