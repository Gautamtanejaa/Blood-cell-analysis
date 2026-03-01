import React, { useCallback, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Upload, ImagePlus, X, CheckCircle2, AlertCircle } from "lucide-react";
import Card from "../components/Card";
import Spinner from "../components/Spinner";
import { api } from "../api/client";

const ALLOWED = ["image/jpeg", "image/png", "image/bmp", "image/webp"];
const MAX_MB = 10;

function FilePreview({ file, onRemove }) {
  const src = URL.createObjectURL(file);
  return (
    <div className="relative group w-full rounded-xl overflow-hidden border border-slate-200 animate-scale-in">
      <img src={src} alt={file.name} className="w-full max-h-64 object-contain bg-slate-50" />
      <div className="absolute inset-0 bg-black/0 group-hover:bg-black/10 transition-colors" />
      <button
        onClick={onRemove}
        className="absolute top-2 right-2 p-1 rounded-full bg-white shadow-md text-slate-600 hover:text-red-500 transition-colors"
      >
        <X size={14} />
      </button>
      <div className="px-3 py-2 bg-white border-t border-slate-100">
        <p className="text-xs text-slate-600 truncate">{file.name}</p>
        <p className="text-xs text-slate-400">{(file.size / 1024).toFixed(1)} KB</p>
      </div>
    </div>
  );
}

export default function ImageUpload() {
  const navigate = useNavigate();
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState(false);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [iouThreshold, setIouThreshold] = useState(0.45);

  const validate = (f) => {
    if (!ALLOWED.includes(f.type)) {
      setError("Unsupported file type. Please upload JPEG, PNG, BMP, or WebP.");
      return false;
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setError(`File too large. Maximum size is ${MAX_MB} MB.`);
      return false;
    }
    return true;
  };

  const handleFile = (f) => {
    setError("");
    setSuccess(false);
    if (validate(f)) setFile(f);
  };

  const onDrop = useCallback((e) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  }, []);

  const onDragOver = (e) => { e.preventDefault(); setDragging(true); };
  const onDragLeave = () => setDragging(false);

  const onInputChange = (e) => {
    const f = e.target.files[0];
    if (f) handleFile(f);
  };

  const handleSubmit = async () => {
    if (!file) return;
    setUploading(true);
    setProgress(0);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("conf_threshold", confThreshold);
      formData.append("iou_threshold", iouThreshold);

      const { data } = await api.uploadImage(formData, (evt) => {
        if (evt.total) setProgress(Math.round((evt.loaded / evt.total) * 100));
      });

      setSuccess(true);
      // Store results in sessionStorage for the Results page
      sessionStorage.setItem("lastResult", JSON.stringify(data));
      sessionStorage.setItem("lastImageUrl", URL.createObjectURL(file));
      setTimeout(() => navigate("/results"), 800);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="max-w-2xl space-y-6">
      {/* Header */}
      <div className="animate-fade-in-down">
        <h1 className="text-2xl font-semibold text-slate-900 dark:text-white">Image Upload</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">Upload a blood smear image to run detection analysis</p>
      </div>

      {/* Drop zone */}
      <Card className="animate-fade-in-up">
        <div
          onDrop={onDrop}
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          onClick={() => !file && inputRef.current?.click()}
          className={`flex flex-col items-center justify-center gap-3 p-10 rounded-2xl border-2 border-dashed transition-colors cursor-pointer ${
            dragging
              ? "border-brand-400 dark:border-brand-500 bg-brand-50 dark:bg-brand-900/20"
              : file
              ? "border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 cursor-default"
              : "border-slate-200 dark:border-slate-700 hover:border-brand-300 dark:hover:border-brand-500 hover:bg-brand-50/50 dark:hover:bg-brand-900/10"
          }`}
        >
          {file ? (
            <FilePreview file={file} onRemove={() => { setFile(null); setSuccess(false); }} />
          ) : (
            <>
              <div className="flex items-center justify-center w-14 h-14 rounded-2xl bg-brand-50 dark:bg-brand-900/30 animate-bounce-slow">
                <ImagePlus size={24} className="text-brand-600 dark:text-brand-400" />
              </div>
              <div className="text-center">
                <p className="text-sm font-medium text-slate-700 dark:text-slate-300">Drop image here or <span className="text-brand-600 dark:text-brand-400">browse</span></p>
                <p className="text-xs text-slate-400 dark:text-slate-500 mt-1">JPEG, PNG, BMP, WebP · Max {MAX_MB} MB</p>
              </div>
            </>
          )}
        </div>
        <input ref={inputRef} type="file" accept="image/*" className="hidden" onChange={onInputChange} />
      </Card>

      {/* Parameters */}
      <Card className="p-5 space-y-4 animate-fade-in-up hover:shadow-lg transition-shadow duration-300">
        <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-300">Detection Parameters</h2>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="text-xs font-medium text-slate-500 dark:text-slate-400 mb-1 block">
              Confidence Threshold &nbsp;<span className="text-brand-600 dark:text-brand-400 font-semibold">{confThreshold.toFixed(2)}</span>
            </label>
            <input
              type="range" min="0.05" max="0.95" step="0.05"
              value={confThreshold}
              onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
              className="w-full accent-brand-600"
            />
          </div>
          <div>
            <label className="text-xs font-medium text-slate-500 dark:text-slate-400 mb-1 block">
              IoU Threshold &nbsp;<span className="text-brand-600 dark:text-brand-400 font-semibold">{iouThreshold.toFixed(2)}</span>
            </label>
            <input
              type="range" min="0.1" max="0.9" step="0.05"
              value={iouThreshold}
              onChange={(e) => setIouThreshold(parseFloat(e.target.value))}
              className="w-full accent-brand-600"
            />
          </div>
        </div>
      </Card>

      {/* Error */}
      {error && (
        <div className="flex items-center gap-2 text-sm text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-900/30 border border-red-200 dark:border-red-800 rounded-xl px-4 py-3 animate-shake">
          <AlertCircle size={15} />
          {error}
        </div>
      )}

      {/* Success */}
      {success && (
        <div className="flex items-center gap-2 text-sm text-emerald-700 dark:text-emerald-300 bg-emerald-50 dark:bg-emerald-900/30 border border-emerald-200 dark:border-emerald-800 rounded-xl px-4 py-3 animate-fade-in">
          <CheckCircle2 size={15} />
          Analysis complete! Redirecting to results…
        </div>
      )}

      {/* Upload progress */}
      {uploading && (
        <div className="space-y-1.5">
          <div className="flex justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Uploading & analysing…</span>
            <span>{progress}%</span>
          </div>
          <div className="h-1.5 bg-slate-100 dark:bg-slate-700 rounded-full overflow-hidden">
            <div
              className="h-full bg-brand-500 dark:bg-brand-400 rounded-full transition-all duration-300"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      )}

      {/* Submit */}
      <button
        onClick={handleSubmit}
        disabled={!file || uploading}
        className="flex items-center justify-center gap-2 w-full py-3 rounded-xl bg-brand-600 dark:bg-brand-500 hover:bg-brand-700 dark:hover:bg-brand-600 disabled:opacity-50 disabled:cursor-not-allowed text-white text-sm font-medium transition-all duration-200 hover:scale-105 active:scale-95 hover:shadow-lg"
      >
        {uploading ? <Spinner size="sm" /> : <Upload size={16} />}
        {uploading ? "Analysing…" : "Run Detection"}
      </button>
    </div>
  );
}
