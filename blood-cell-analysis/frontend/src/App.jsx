import React from "react";
import { Routes, Route, Navigate } from "react-router-dom";
import { AuthProvider } from "./context/AuthContext";
import { ThemeProvider } from "./context/ThemeContext";
import ProtectedRoute from "./components/ProtectedRoute";
import Layout from "./components/Layout";
import Login from "./pages/Login";
import Dashboard from "./pages/Dashboard";
import ImageUpload from "./pages/ImageUpload";
import Results from "./pages/Results";
import ChatInterface from "./pages/ChatInterface";

export default function App() {
  return (
    <ThemeProvider>
      <AuthProvider>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route
            path="/"
            element={
              <ProtectedRoute>
                <Layout />
              </ProtectedRoute>
            }
          >
            <Route index element={<Navigate to="/dashboard" replace />} />
            <Route path="dashboard" element={<Dashboard />} />
            <Route path="upload" element={<ImageUpload />} />
            <Route path="results" element={<Results />} />
            <Route path="chat" element={<ChatInterface />} />
          </Route>
        </Routes>
      </AuthProvider>
    </ThemeProvider>
  );
}
