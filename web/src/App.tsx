import { useEffect } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import RequireAuth from "./components/common/RequireAuth";
import RequireAdmin from "./components/common/RequireAdmin";
import LoginPage from "./app/login/page";
import TutorPage from "./app/tutor/page";
import AdminLayout from "./app/admin/_ui/AdminLayout";
import TracingTab from "./app/admin/_ui/TracingTab";
import SessionsTab from "./app/admin/_ui/SessionsTab";
import EvaluateTab from "./app/admin/_ui/EvaluateTab";
import EscalationsTab from "./app/admin/_ui/EscalationsTab";
import PromptsTab from "./app/admin/_ui/PromptsTab";
import FewShotExamplesTab from "./app/admin/_ui/FewShotExamplesTab";
import ToolsTab from "./app/admin/_ui/ToolsTab";
import ToolDomainsTab from "./app/admin/_ui/ToolDomainsTab";
import EscalationDetailPage from "./app/admin/escalations/detail/page";
import ThreadDetailPage from "./app/admin/sessions/thread/page";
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
                <AdminLayout />
              </RequireAdmin>
            </RequireAuth>
          }
        >
          <Route index element={<Navigate to="tracing" replace />} />
          <Route path="tracing" element={<TracingTab />} />
          <Route path="sessions" element={<SessionsTab />} />
          <Route path="sessions/:threadId" element={<ThreadDetailPage />} />
          <Route path="evaluate" element={<EvaluateTab />} />
          <Route path="escalations" element={<EscalationsTab />} />
          <Route path="escalations/:id" element={<EscalationDetailPage />} />
          <Route path="prompts" element={<PromptsTab />} />
          <Route path="few-shot-examples" element={<FewShotExamplesTab />} />
          <Route path="tools" element={<ToolsTab />} />
          <Route path="tool-domains" element={<ToolDomainsTab />} />
        </Route>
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
