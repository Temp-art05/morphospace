// Danh sách trang web. Test Python (tests/test_help_registry.py) đọc tệp này bằng regex
// để bảo đảm mỗi trang có mục trong registry trợ giúp.
export const PAGES = [
  { id: "map", path: "/", help: "space.map" },
  { id: "decide", path: "#/decide", help: "ua.board" },
  { id: "alerts", path: "#/alerts", help: "ua.daily" },
  { id: "journal", path: "#/journal", help: "ua.journal" },
  { id: "apps", path: "#/apps", help: "app.wizard" },
] as const;
