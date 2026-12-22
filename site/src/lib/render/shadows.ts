// Soft shadows for every render on the site: percentage-closer soft shadows
// (PCSS) in place of three.js' fixed-kernel PCF. A blocker search finds how
// far the occluder is from the receiver; the filter widens with that gap, so
// a crater rim casts a crisp shadow where it starts and a soft one where it
// ends, like real sunlight. Both kernels are rotated per pixel (interleaved
// gradient noise), which trades banding for a fine grain the film grain
// hides.
//
// Renderers that use it set `shadowMap.type = PCFShadowMap`. A light's
// `shadow.radius` is its largest penumbra in shadow-map texels, and
// `shadow.blurSamples` is unused.
import { ShaderChunk } from 'three';
import { quality } from './quality';

const { shadowSearch, shadowFilter } = quality.compiled;

const PCSS = /* glsl */ `
		#if defined( SHADOWMAP_TYPE_PCF )

			// Crater kit: PCSS (blocker search, then a penumbra-wide filter).
			vec2 texelSize = vec2( 1.0 ) / shadowMapSize;
			float spin = 6.2831853 * fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) );
			float sn = sin( spin );
			float cs = cos( spin );
			mat2 rot = mat2( cs, sn, -sn, cs );
			float searchRadius = max( shadowRadius, 1.0 );
			float blockers = 0.0;
			float blockerDepth = 0.0;
			for ( int i = 0; i < ${shadowSearch}; i ++ ) {
				float r = sqrt( ( float( i ) + 0.5 ) / ${shadowSearch}.0 );
				float a = float( i ) * 2.39996323;
				vec2 offset = rot * vec2( cos( a ), sin( a ) ) * r * searchRadius * texelSize;
				float depth = unpackRGBAToDepth( texture2D( shadowMap, shadowCoord.xy + offset ) );
				if ( depth < shadowCoord.z ) {
					blockers += 1.0;
					blockerDepth += depth;
				}
			}
			if ( blockers > 0.0 ) {
				float gap = shadowCoord.z - blockerDepth / blockers;
				// Penumbra grows with the receiver-to-blocker gap (depth units of
				// the light's tight orthographic frustum).
				float penumbra = clamp( gap * 90.0 * searchRadius, 1.25, searchRadius );
				float lit = 0.0;
				for ( int i = 0; i < ${shadowFilter}; i ++ ) {
					float r = sqrt( ( float( i ) + 0.5 ) / ${shadowFilter}.0 );
					float a = float( i ) * 2.39996323 + 1.1;
					vec2 offset = rot * vec2( cos( a ), sin( a ) ) * r * penumbra * texelSize;
					lit += texture2DCompare( shadowMap, shadowCoord.xy + offset, shadowCoord.z );
				}
				shadow = lit / ${shadowFilter}.0;
			}

		#elif defined( SHADOWMAP_TYPE_PCF_SOFT )`;

let installed = false;

/** Patches three's shadow chunk once, before any material compiles. */
export function installSoftShadows() {
  if (installed) return;
  installed = true;
  const source = ShaderChunk.shadowmap_pars_fragment;
  const start = source.indexOf('#if defined( SHADOWMAP_TYPE_PCF )');
  const end = source.indexOf('#elif defined( SHADOWMAP_TYPE_PCF_SOFT )');
  if (start < 0 || end < start) {
    console.warn('Crater: three.js shadow chunk changed; keeping its PCF');
    return;
  }
  ShaderChunk.shadowmap_pars_fragment = source.slice(0, start) + PCSS.trim() + source.slice(end + '#elif defined( SHADOWMAP_TYPE_PCF_SOFT )'.length);
}
