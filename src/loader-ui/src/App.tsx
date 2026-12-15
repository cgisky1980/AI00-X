import { BrowserRouter, Routes, Route } from "react-router-dom";
import { AuthProvider, AuthGuard, GuestGuard } from "@/components/AuthProvider";
import { WindowShell } from "@/components/WindowShell";
import { I18nProvider } from "@/lib/i18n";
import { LoginPage } from "@/pages/Login";
import { ForgotPasswordPage } from "@/pages/ForgotPassword";
import { HomePage } from "@/pages/Home";

function App() {
  return (
    <BrowserRouter>
      <I18nProvider>
        <AuthProvider>
          {/* 窗口框架（标题栏 + 内容区）全窗口只此一处，页面只负责内容 */}
          <WindowShell>
            <Routes>
              <Route
                path="/login"
                element={
                  <GuestGuard>
                    <LoginPage />
                  </GuestGuard>
                }
              />
              {/* 忘记密码：公开路由，无需鉴权 */}
              <Route
                path="/forgot-password"
                element={<ForgotPasswordPage />}
              />
              <Route
                path="/"
                element={
                  <AuthGuard>
                    <HomePage />
                  </AuthGuard>
                }
              />
            </Routes>
          </WindowShell>
        </AuthProvider>
      </I18nProvider>
    </BrowserRouter>
  );
}

export default App;
