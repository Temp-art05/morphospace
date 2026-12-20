/** Icon SVG nét bo tròn (đầu nét, góc nối tròn), kiểu SF Symbols / Material Symbols Rounded.
 *  Dùng thay ký tự chữ (ⓘ, ×…) vốn răng cưa và lệ thuộc font. */
const PATHS = {
  info: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 11v5" />
      <circle cx="12" cy="7.75" r="0.6" fill="currentColor" />
    </>
  ),
  close: <path d="M7 7l10 10M17 7 7 17" />,
  map: (
    <>
      <circle cx="7" cy="8" r="2" />
      <circle cx="16.5" cy="6.5" r="1.5" />
      <circle cx="15" cy="15.5" r="2.5" />
      <circle cx="6.5" cy="17" r="1.5" />
    </>
  ),
  decide: (
    <>
      <path d="M4 7.5 6 9.5 9.5 6" />
      <path d="M13 8h7" />
      <path d="M4 16.5 6 18.5 9.5 15" />
      <path d="M13 17h7" />
    </>
  ),
  bell: (
    <>
      <path d="M6 16V11a6 6 0 1 1 12 0v5l1.5 2h-15Z" />
      <path d="M10 20.5a2.2 2.2 0 0 0 4 0" />
    </>
  ),
  book: (
    <>
      <path d="M5 5.5A2.5 2.5 0 0 1 7.5 3H19v15H7.5A2.5 2.5 0 0 0 5 20.5Z" />
      <path d="M5 20.5A2.5 2.5 0 0 1 7.5 18H19v3H7.5" />
    </>
  ),
  plusApp: (
    <>
      <rect x="3.5" y="3.5" width="17" height="17" rx="5" />
      <path d="M12 8.5v7M8.5 12h7" />
    </>
  ),
} as const;

export type IconName = keyof typeof PATHS;

export default function Icon({ name, size = 18, className }: { name: IconName; size?: number; className?: string }) {
  return (
    <svg
      className={className ? `icon ${className}` : "icon"}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {PATHS[name]}
    </svg>
  );
}
