// Explicit scope selection is not a performance-based winner selector.
// Default remains both libraries; excluded/refused lanes must stay documented.
export function nativeSelection(args) {
  const [destination, scale, ...options] = args;
  if (!destination || !['small','medium','huge','giant','custom'].includes(scale)
    || options.length % 2) throw Error('invalid native adjacency arguments');
  const flags = new Map();
  for (let i=0;i<options.length;i+=2) {
    if (!['--custom-fixture-id','--native-roles'].includes(options[i])
      || flags.has(options[i])) throw Error('unknown or repeated native adjacency option');
    flags.set(options[i], options[i+1]);
  }
  const customId = flags.get('--custom-fixture-id');
  if (scale === 'custom' ? !customId : flags.has('--custom-fixture-id'))
    throw Error('custom fixture ID is required only for custom scale');
  const roles = (flags.get('--native-roles') ?? 'trueform,meshlib').split(',');
  if (!roles.length || new Set(roles).size !== roles.length
    || roles.some(role=>!['trueform','meshlib'].includes(role)))
    throw Error('native roles must be trueform, meshlib or trueform,meshlib');
  // Canonical forward order cannot be chosen based on favorable timings.
  const nativeRoles = ['trueform','meshlib'].filter(role=>roles.includes(role));
  const forward = ['cpu', ...nativeRoles];
  return {destination, scale, customId, nativeRoles, timingOrder:[forward,[...forward].reverse()]};
}
