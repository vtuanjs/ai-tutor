import { useEffect } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import RequireAuth from "./components/common/RequireAuth";
import RequireAdmin from "./components/common/RequireAdmin";
import LoginPage from "./app/login/page";
import TutorPage from "./app/tutor/page";
import AdminPage from "./app/admin/page";
import EscalationDetailPage from "./app/admin/escalations/detail/page";
import SessionDetailPage from "./app/admin/sessions/detail/page";
import { initAuth } from "./lib/auth";

export default function App() {
  useEffect(() => {
    initAuth();
  }, []);

  return (
    <BrowserRouter>
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route
          path="/admin"
          element={
            <RequireAuth>
              <RequireAdmin>
                <AdminPage />
              </RequireAdmin>
            </RequireAuth>
          }
        />
        <Route
          path="/admin/escalations/:id"
          element={
            <RequireAuth>
              <RequireAdmin>
                <EscalationDetailPage />
              </RequireAdmin>
            </RequireAuth>
          }
        />
        <Route
          path="/admin/sessions/:id"
          element={
            <RequireAuth>
              <RequireAdmin>
                <SessionDetailPage />
              </RequireAdmin>
            </RequireAuth>
          }
        />
        <Route
          path="/*"
          element={
            <RequireAuth>
              <TutorPage />
            </RequireAuth>
          }
        />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
