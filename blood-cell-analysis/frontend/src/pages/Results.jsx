import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Upload, AlertCircle, ChevronDown, ChevronUp } from "lucide-react";
import {
  PieChart, Pie, Cell, Tooltip, ResponsiveContainer, Legend,
} from "recharts";
import Card from "../components/Card";
import Badge from "../components/Badge";

const COLORS = [
  "#3b82f6","#10b981","#f59e0b","#ef4444",
  "#8b5cf6","#06b6d4","#f97316","#84cc16",
];

function confidenceVariant(c) {
  if (c >= 0.75) return "green";
  if (c >= 0.5)  return "yellow";
  return "red";
}

function BBoxOverlay({ detections, imgWidth, imgHeight, displayWidth, displayHeight }) {
  if (!detections?.length || !imgWidth || !imgHeight) return null;
  const scaleX = displayWidth / imgWidth;
  const scaleY = displayHeight / imgHeight;

  return (
    <svg
      className="absolute inset-0 pointer-events-none"
      width={displayWidth}
      height={displayHeight}
    >
      {detections.map((d, i) => {
        const [x1, y1, x2, y2] = d.bbox;
        const x = x1 * scaleX;
        const y = y1 * scaleY;
        const w = (x2 - x1) * scaleX;
        const h = (y2 - y1) * scaleY;
        const color = COLORS[i % COLORS.length];
        return (
          <g key={i}>
            <rect x={x} y={y} width={w} height={h} fill="none" stroke={color} strokeWidth="1.5" rx="2" />
            <rect x={x} y={y - 16} width={Math.max(w, 60)} height={16} fill={color} rx="2" opacity={0.85} />
            <text x={x + 4} y={y - 4} fill="white" fontSize="10" fontWeight="600">
              {d.class_name} {(d.confidence * 100).toFixed(0)}%
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function DetectionRow({ det, index }) {
  const [expanded, setExpanded] = useState(false);
  return (
    <div className="border border-slate-100 rounded-xl overflow-hidden animate-fade-in-up hover:shadow-md transition-shadow duration-200" style={{ animationDelay: `${index * 50}ms` }}>
      <button
        onClick={() => setExpanded((v) => !v)}
        className="flex items-center justify-between w-full px-4 py-3 bg-white dark:bg-slate-800 hover:bg-slate-50 dark:hover:bg-slate-700 text-left transition-all duration-200 hover:scale-[1.02]"
      >
        <div className="flex items-center gap-3">
          <span
            className="w-2.5 h-2.5 rounded-full shrink-0"
            style={{ background: COLORS[index % COLORS.length] }}
          />
          <span className="text-sm font-medium text-slate-800 dark:text-slate-200">{det.class_name}</span>
          <Badge label={`${(det.confidence * 100).toFixed(1)}%`} variant={confidenceVariant(det.confidence)} />
        </div>
        {expanded ? <ChevronUp size={15} className="text-slate-400 dark:text-slate-500" /> : <ChevronDown size={15} className="text-slate-400 dark:text-slate-500" />}
      </button>
      {expanded && (
        <div className="px-4 pb-3 bg-slate-50 dark:bg-slate-900 border-t border-slate-100 dark:border-slate-700 animate-fade-in">
          <div className="grid grid-cols-2 gap-x-6 gap-y-1 mt-2 text-xs text-slate-600 dark:text-slate-400">
            <span className="text-slate-400 dark:text-slate-500">Class ID</span><span>{det.class_id}</span>
            <span className="text-slate-400 dark:text-slate-500">Confidence</span><span>{(det.confidence * 100).toFixed(2)}%</span>
            <span className="text-slate-400 dark:text-slate-500">Bounding Box</span>
            <span>[{det.bbox.map((v) => v.toFixed(1)).join(", ")}]</span>
          </div>
        </div>
      )}
    </div>
  );
}

export default function Results() {
  const navigate = useNavigate();
  const [result, setResult]   = useState(null);
  const [imageUrl, setImageUrl] = useState(null);
  const [imgSize, setImgSize]  = useState({ w: 0, h: 0, dw: 0, dh: 0 });

  useEffect(() => {
    const raw = sessionStorage.getItem("lastResult");
    const url = sessionStorage.getItem("lastImageUrl");
    if (raw) setResult(JSON.parse(raw));
    if (url) setImageUrl(url);
  }, []);

  const onImgLoad = (e) => {
    const el = e.currentTarget;
    setImgSize({
      w: result?.image_width  || el.naturalWidth,
      h: result?.image_height || el.naturalHeight,
      dw: el.offsetWidth,
      dh: el.offsetHeight,
    });
  };

  // Aggregate detections for pie chart
  const classCounts = {};
  (result?.detections || []).forEach((d) => {
    classCounts[d.class_name] = (classCounts[d.class_name] || 0) + 1;
  });
  const pieData = Object.entries(classCounts).map(([name, value]) => ({ name, value }));

  if (!result) {
    return (
      <div className="flex flex-col items-center justify-center h-80 gap-4 text-slate-500 dark:text-slate-400">
        <AlertCircle size={36} className="text-slate-300 dark:text-slate-600" />
        <p className="text-sm">No results yet. Upload an image first.</p>
        <button
          onClick={() => navigate("/upload")}
          className="flex items-center gap-2 px-4 py-2 rounded-xl bg-brand-600 dark:bg-brand-500 hover:bg-brand-700 dark:hover:bg-brand-600 text-white text-sm font-medium transition-all duration-200 hover:scale-105 active:scale-95"
        >
          <Upload size={15} />
          Go to Upload
        </button>
      </div>
    );
  }

  return (
    <div className="max-w-5xl space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between animate-fade-in-down">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900 dark:text-white">Detection Results</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-1">
            {result.num_detections} object{result.num_detections !== 1 ? "s" : ""} detected
            {result.processing_time_ms != null && ` · ${result.processing_time_ms} ms`}
          </p>
        </div>
        <button
          onClick={() => navigate("/upload")}
          className="flex items-center gap-2 px-4 py-2 rounded-xl border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300 text-sm font-medium transition-all duration-200 hover:scale-105 active:scale-95"
        >
          <Upload size={15} />
          New Upload
        </button>
      </div>

      {/* Disclaimer */}
      <div className="text-xs text-amber-700 dark:text-amber-300 bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 rounded-xl px-4 py-2.5 animate-fade-in">
        AI-generated results — for research use only. Not a substitute for expert pathologist review.
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Image with overlays */}
        <Card className="lg:col-span-2 p-4 animate-fade-in-up hover:shadow-lg transition-shadow duration-300">
          <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-300 mb-3">Annotated Image</h2>
          {imageUrl ? (
            <div className="relative inline-block w-full">
              <img
                src={imageUrl}
                alt="Uploaded blood smear"
                className="w-full rounded-lg object-contain bg-slate-50"
                onLoad={onImgLoad}
              />
              <BBoxOverlay
                detections={result.detections}
                imgWidth={imgSize.w}
                imgHeight={imgSize.h}
                displayWidth={imgSize.dw}
                displayHeight={imgSize.dh}
              />
            </div>
          ) : (
            <div className="h-48 flex items-center justify-center bg-slate-50 dark:bg-slate-900 rounded-xl text-slate-400 dark:text-slate-500 text-sm">
              Image preview unavailable
            </div>
          )}
        </Card>

        {/* Pie chart */}
        <Card className="p-5 flex flex-col animate-fade-in-up hover:shadow-lg transition-shadow duration-300">
          <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-300 mb-3">Cell Composition</h2>
          {pieData.length > 0 ? (
            <ResponsiveContainer width="100%" height={200}>
              <PieChart>
                <Pie data={pieData} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={70} strokeWidth={1.5}>
                  {pieData.map((_, i) => (
                    <Cell key={i} fill={COLORS[i % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{ borderRadius: 10, border: "none", boxShadow: "0 4px 20px rgba(0,0,0,.08)", fontSize: 12 }}
                />
                <Legend iconType="circle" iconSize={10} wrapperStyle={{ fontSize: 11 }} />
              </PieChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex-1 flex items-center justify-center text-sm text-slate-400 dark:text-slate-500">No detections</div>
          )}
          {/* Summary stats */}
          <div className="mt-auto pt-4 border-t border-slate-100 grid grid-cols-2 gap-3">
            <div className="text-center">
              <p className="text-lg font-semibold text-slate-900 dark:text-white">{result.num_detections}</p>
              <p className="text-xs text-slate-400 dark:text-slate-500">Total Cells</p>
            </div>
            <div className="text-center">
              <p className="text-lg font-semibold text-slate-900 dark:text-white">{pieData.length}</p>
              <p className="text-xs text-slate-400 dark:text-slate-500">Cell Types</p>
            </div>
          </div>
        </Card>
      </div>

      {/* Detection list */}
      <Card className="p-5 animate-fade-in-up hover:shadow-lg transition-shadow duration-300">
        <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-300 mb-3">
          Detection Details
          <span className="ml-2 text-xs font-normal text-slate-400 dark:text-slate-500">
            ({result.detections.length} detections)
          </span>
        </h2>
        {result.detections.length === 0 ? (
          <p className="text-sm text-slate-400 dark:text-slate-500 text-center py-6">No objects detected above the confidence threshold.</p>
        ) : (
          <div className="space-y-2 max-h-80 overflow-y-auto scrollbar-thin pr-1">
            {result.detections.map((det, i) => (
              <DetectionRow key={i} det={det} index={i} />
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
