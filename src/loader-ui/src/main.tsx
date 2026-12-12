import React from "react";
import ReactDOM from "react-dom/client";
import "@ai00-x/design-system/styles.css";
import "./index.css";
import App from "./App";
import { initLoaderTheme } from "./lib/theme";

initLoaderTheme();

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
