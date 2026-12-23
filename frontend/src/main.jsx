import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/public-sans/index.css";
import "@fontsource-variable/stix-two-text/index.css";
import "@fontsource-variable/stix-two-text/wght-italic.css";
import App from "./App.jsx";
import "./hg.css";
import "./app.css";

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
