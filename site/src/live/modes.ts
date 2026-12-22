import { LANE_NAMES, type GpuIssue, type Lane } from './protocol';

const choices: Lane[] = ['cpu', 'emit', 'resident'];
const labels: Record<Lane, string> = {
  cpu: 'Compute on the CPU.',
  emit: 'Use GPU acceleration and return the result to the CPU.',
  resident: 'Use GPU acceleration and keep the result on the GPU.',
};

interface ModeLimits {
  /** Modes implemented for the current model, before browser and option checks. */
  supported: readonly Lane[];
  issue?: GpuIssue;
  hint?: string;
  blocked?: string;
}

function unavailable(lane: Lane, limits: ModeLimits): string {
  // A different browser cannot add a missing renderer or change the chosen model.
  if (!limits.supported.includes(lane)) {
    if (limits.hint) return limits.hint;
    return limits.supported.includes('emit')
      ? 'This preview needs a CPU copy of the result for drawing.'
      : 'This preview runs on the CPU only.';
  }
  switch (limits.issue) {
    case 'unavailable':
      if (!globalThis.isSecureContext) return 'Open this preview over HTTPS to use WebGPU.';
      return navigator.gpu
        ? 'WebGPU is unavailable in this browser’s preview worker.'
        : 'WebGPU is unavailable in this browser or on this device.';
    case 'startup':
      return 'Crater could not open a WebGPU device in this browser.';
    case 'lost':
      return 'The WebGPU device was lost. Reload the page to try again.';
  }
  return limits.blocked ?? 'This GPU operation failed on this device. CPU is still available.';
}

let pickerId = 0;

/** Keep unavailable modes focusable. Keyboard and touch visitors need the reason, too. */
export function modePicker(
  group: HTMLElement,
  selected: Lane,
  available: Lane[],
  limits: ModeLimits,
  select: (lane: Lane) => void,
  laneId: (lane: Lane) => string = (lane) => lane,
) {
  const id = ++pickerId;
  const buttons = choices.map((lane) => {
    const button = document.createElement('button');
    const label = LANE_NAMES[lane];
    const enabled = available.includes(lane);
    const tip = document.createElement('span');
    tip.className = 'lane-tip';
    tip.id = `mode-tip-${id}-${lane}`;
    tip.role = 'tooltip';
    tip.textContent = enabled ? labels[lane] : unavailable(lane, limits);
    button.type = 'button';
    button.dataset.lane = laneId(lane);
    button.setAttribute('aria-label', label);
    button.setAttribute('aria-describedby', tip.id);
    button.setAttribute('aria-disabled', String(!enabled));
    button.setAttribute('aria-pressed', String(lane === selected));
    button.append(label, tip);
    button.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        button.classList.add('tip-dismissed');
        event.stopPropagation();
        event.preventDefault();
      }
    });
    const reveal = () => button.classList.remove('tip-dismissed');
    button.addEventListener('pointerenter', reveal);
    button.addEventListener('focus', reveal);
    button.addEventListener('click', (event) => {
      if (event.target === tip) return;
      if (!enabled) {
        button.focus({ preventScroll: true });
        reveal();
        return;
      }
      if (button.getAttribute('aria-pressed') === 'true') return;
      for (const other of buttons) other.setAttribute('aria-pressed', String(other === button));
      select(lane);
    });
    return button;
  });
  group.replaceChildren(...buttons);
  group.hidden = false;
}
