import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles.css";

// Không bọc StrictMode: chế độ dev của nó tạo/huỷ WebGL context hai lần trên cùng canvas.
createRoot(document.getElementById("root")!).render(<App />);
