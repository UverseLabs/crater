import type { SVGProps } from 'react'

type IconProps = SVGProps<SVGSVGElement>

function IconFrame({ children, ...props }: IconProps) {
  return (
    <svg
      aria-hidden="true"
      fill="none"
      viewBox="0 0 24 24"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="1.5"
      {...props}
    >
      {children}
    </svg>
  )
}

export function UnionIcon(props: IconProps) {
  return (
    <IconFrame {...props}>
      <circle cx="9" cy="12" r="6" />
      <circle cx="15" cy="12" r="6" />
      <path d="M12 7.1a6 6 0 0 1 0 9.8" />
    </IconFrame>
  )
}

export function DifferenceIcon(props: IconProps) {
  return (
    <IconFrame {...props}>
      <path d="M11.7 17.8A6 6 0 1 1 11.7 6.2 6 6 0 0 0 11.7 17.8Z" />
      <path d="M12 7.1a6 6 0 0 1 0 9.8" />
      <circle cx="15" cy="12" r="6" strokeDasharray="1.6 2.4" />
    </IconFrame>
  )
}

export function IntersectionIcon(props: IconProps) {
  return (
    <IconFrame {...props}>
      <circle cx="9" cy="12" r="6" strokeDasharray="2 2.2" />
      <circle cx="15" cy="12" r="6" strokeDasharray="2 2.2" />
      <path d="M12 7.1a6 6 0 0 1 0 9.8A6 6 0 0 1 12 7.1Z" />
    </IconFrame>
  )
}

export function MoveIcon(props: IconProps) {
  return (
    <IconFrame {...props}>
      <path d="M12 3v18M3 12h18M12 3l-2.5 2.5M12 3l2.5 2.5M21 12l-2.5-2.5M21 12l-2.5 2.5M12 21l-2.5-2.5M12 21l2.5-2.5M3 12l2.5-2.5M3 12l2.5 2.5" />
    </IconFrame>
  )
}

export function FrameIcon(props: IconProps) {
  return (
    <IconFrame {...props}>
      <path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5" />
      <circle cx="12" cy="12" r="3.5" />
    </IconFrame>
  )
}

export function ResetIcon(props: IconProps) {
  return (
    <IconFrame {...props}>
      <path d="M5 7V3M5 3h4" />
      <path d="M5.6 6.1A8 8 0 1 1 4.4 15" />
    </IconFrame>
  )
}

export function RunIcon(props: IconProps) {
  return (
    <IconFrame {...props}>
      <path d="m8 5 11 7-11 7V5Z" />
    </IconFrame>
  )
}

export function CompareIcon(props: IconProps) {
  return (
    <IconFrame {...props}>
      <path d="M7 4v16M17 4v16M3 8h8M13 16h8M8 5l3 3-3 3M16 13l-3 3 3 3" />
    </IconFrame>
  )
}

export function MenuIcon(props: IconProps) {
  return (
    <IconFrame {...props}>
      <path d="M4 7h16M4 12h16M4 17h16" />
    </IconFrame>
  )
}

export function ChevronIcon(props: IconProps) {
  return (
    <IconFrame {...props}>
      <path d="m8 10 4 4 4-4" />
    </IconFrame>
  )
}
