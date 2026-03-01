import React, { useEffect, useRef, useState } from "react";
import {
  Send, Bot, User, Trash2, AlertCircle, BookOpen, Info,
} from "lucide-react";
import Card from "../components/Card";
import Spinner from "../components/Spinner";
import { api } from "../api/client";

const WELCOME = {
  id: "welcome",
  role: "assistant",
  text: "Hello! I'm your Hematology AI assistant. I can answer questions about blood cell biology, CBC interpretation, hematological conditions, smear morphology, and related laboratory topics.\n\nPlease note: my responses are for educational purposes only and do not constitute medical advice.",
  references: [],
  confidence: null,
  isWelcome: true,
};

const SUGGESTIONS = [
  "What are the morphological features of sickle cell anemia?",
  "Explain the difference between macrocytic and microcytic anemia.",
  "What does a raised neutrophil count indicate?",
  "How is a peripheral blood smear prepared and stained?",
];

function ConfidencePill({ note }) {
  if (!note || note === "N/A") return null;
  const lower = note.toLowerCase();
  const color =
    lower.startsWith("high")     ? "bg-emerald-100 text-emerald-700" :
    lower.startsWith("moderate") ? "bg-amber-100 text-amber-700"     :
                                   "bg-red-100 text-red-700";
  return (
    <span className={`inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full font-medium ${color}`}>
      <Info size={10} />
      {note}
    </span>
  );
}

function References({ refs }) {
  if (!refs?.length) return null;
  return (
    <div className="mt-2 pt-2 border-t border-slate-100">
      <p className="text-xs font-semibold text-slate-500 flex items-center gap-1 mb-1">
        <BookOpen size={11} /> References
      </p>
      <ul className="space-y-0.5">
        {refs.map((r, i) => (
          <li key={i} className="text-xs text-slate-500">
            <span className="font-medium text-slate-600">{r.source}</span>
            {r.detail && <span className="text-slate-400"> — {r.detail}</span>}
          </li>
        ))}
      </ul>
    </div>
  );
}

function Message({ msg }) {
  const isUser = msg.role === "user";

  if (isUser) {
    return (
      <div className="flex justify-end animate-fade-in-up">
        <div className="flex items-end gap-2 max-w-[75%]">
          <div className="bg-brand-600 dark:bg-brand-500 text-white text-sm px-4 py-2.5 rounded-2xl rounded-br-sm leading-relaxed shadow-md">
            {msg.text}
          </div>
          <div className="flex items-center justify-center w-7 h-7 rounded-full bg-slate-200 dark:bg-slate-700 shrink-0 mb-0.5">
            <User size={14} className="text-slate-600 dark:text-slate-300" />
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex items-start gap-2 max-w-[85%] animate-fade-in-up">
      <div className={`flex items-center justify-center w-7 h-7 rounded-full shrink-0 mt-0.5 ${
        msg.isWelcome ? "bg-brand-100 dark:bg-brand-900/30" : "bg-slate-100 dark:bg-slate-700"
      }`}>
        <Bot size={14} className={msg.isWelcome ? "text-brand-600 dark:text-brand-400" : "text-slate-600 dark:text-slate-300"} />
      </div>
      <div className="bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-2xl rounded-tl-sm px-4 py-3 shadow-sm flex-1 hover:shadow-md transition-all duration-200">
        {msg.outOfDomain && (
          <div className="flex items-center gap-1.5 text-xs text-amber-700 dark:text-amber-300 bg-amber-50 dark:bg-amber-900/30 px-2 py-1 rounded-lg mb-2">
            <AlertCircle size={11} />
            Out-of-domain question
          </div>
        )}
        <p className="text-sm text-slate-800 dark:text-slate-200 leading-relaxed whitespace-pre-wrap">{msg.text}</p>
        {msg.confidence && (
          <div className="mt-2">
            <ConfidencePill note={msg.confidence} />
          </div>
        )}
        <References refs={msg.references} />
        {msg.disclaimer && (
          <p className="mt-2 text-xs text-slate-400 dark:text-slate-500 italic">{msg.disclaimer}</p>
        )}
      </div>
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="flex items-start gap-2 animate-fade-in">
      <div className="flex items-center justify-center w-7 h-7 rounded-full bg-slate-100 dark:bg-slate-700 shrink-0 mt-0.5">
        <Bot size={14} className="text-slate-600 dark:text-slate-300" />
      </div>
      <div className="bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-2xl rounded-tl-sm px-4 py-3 shadow-sm">
        <div className="flex items-center gap-1.5">
          {[0, 150, 300].map((delay) => (
            <span
              key={delay}
              className="w-1.5 h-1.5 rounded-full bg-slate-400 dark:bg-slate-500 animate-bounce"
              style={{ animationDelay: `${delay}ms` }}
            />
          ))}
        </div>
      </div>
    </div>
  );
}

export default function ChatInterface() {
  const [messages, setMessages] = useState([WELCOME]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const bottomRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const sendMessage = async (text) => {
    const question = (text ?? input).trim();
    if (!question || loading) return;

    setInput("");
    setError("");
    setMessages((prev) => [
      ...prev,
      { id: Date.now(), role: "user", text: question },
    ]);
    setLoading(true);

    try {
      const history = messages
        .filter((m) => !m.isWelcome)
        .map((m) => ({ role: m.role === "user" ? "user" : "model", content: m.text }));

      const { data } = await api.chat({ question, history });

      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: "assistant",
          text: data.answer,
          references: data.references_section || [],
          confidence: data.confidence_note || null,
          disclaimer: data.disclaimer || null,
          outOfDomain: data.out_of_domain || false,
        },
      ]);
    } catch (err) {
      setError(err.message);
      // Remove the user message on error so they can retry
      setMessages((prev) => prev.slice(0, -1));
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const clearHistory = () => {
    setMessages([WELCOME]);
    setError("");
  };

  return (
    <div className="flex flex-col h-[calc(100vh-4rem)] max-w-3xl">
      {/* Header */}
      <div className="flex items-center justify-between mb-4 shrink-0 animate-fade-in-down">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900 dark:text-white">Hematology AI Chat</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400 mt-0.5">Domain-restricted educational assistant</p>
        </div>
        <button
          onClick={clearHistory}
          className="flex items-center gap-1.5 text-xs text-slate-500 dark:text-slate-400 hover:text-red-500 dark:hover:text-red-400 transition-all duration-200 px-3 py-1.5 rounded-lg hover:bg-red-50 dark:hover:bg-red-900/20 hover:scale-105 active:scale-95"
        >
          <Trash2 size={13} />
          Clear chat
        </button>
      </div>

      {/* Disclaimer banner */}
      <div className="flex items-center gap-2 bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 rounded-xl px-3 py-2 mb-4 shrink-0 animate-fade-in">
        <AlertCircle size={13} className="text-amber-600 dark:text-amber-400 shrink-0" />
        <p className="text-xs text-amber-700 dark:text-amber-300">
          Educational use only — responses do not constitute medical advice. Always consult a qualified hematologist for clinical decisions.
        </p>
      </div>

      {/* Message area */}
      <Card className="flex-1 overflow-y-auto p-5 space-y-4 scrollbar-thin animate-fade-in-up">
        {messages.map((msg) => (
          <Message key={msg.id} msg={msg} />
        ))}
        {loading && <TypingIndicator />}
        <div ref={bottomRef} />
      </Card>

      {/* Suggestion chips (show only on welcome state) */}
      {messages.length === 1 && !loading && (
        <div className="mt-3 flex flex-wrap gap-2 shrink-0 animate-fade-in">
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              onClick={() => sendMessage(s)}
              className="text-xs text-brand-700 dark:text-brand-300 bg-brand-50 dark:bg-brand-900/30 border border-brand-200 dark:border-brand-800 hover:bg-brand-100 dark:hover:bg-brand-900/50 px-3 py-1.5 rounded-full transition-all duration-200 hover:scale-105 active:scale-95"
            >
              {s}
            </button>
          ))}
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="mt-2 flex items-center gap-2 text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-900/30 border border-red-200 dark:border-red-800 rounded-xl px-3 py-2 shrink-0 animate-shake">
          <AlertCircle size={13} />
          {error}
        </div>
      )}

      {/* Input */}
      <div className="mt-3 shrink-0 animate-fade-in-up">
        <div className="flex items-end gap-2 bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-2xl px-4 py-2.5 shadow-sm focus-within:border-brand-400 dark:focus-within:border-brand-500 transition-colors">
          <textarea
            ref={inputRef}
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a hematology question…"
            className="flex-1 resize-none outline-none text-sm text-slate-800 dark:text-slate-200 placeholder-slate-400 dark:placeholder-slate-500 max-h-32 scrollbar-thin bg-transparent"
            style={{ lineHeight: "1.5rem" }}
          />
          <button
            onClick={() => sendMessage()}
            disabled={!input.trim() || loading}
            className="flex items-center justify-center w-8 h-8 rounded-xl bg-brand-600 dark:bg-brand-500 hover:bg-brand-700 dark:hover:bg-brand-600 disabled:opacity-40 disabled:cursor-not-allowed text-white transition-all duration-200 hover:scale-110 active:scale-95 shrink-0"
          >
            {loading ? <Spinner size="sm" className="text-white" /> : <Send size={14} />}
          </button>
        </div>
        <p className="text-xs text-slate-400 dark:text-slate-500 mt-1.5 text-center">
          Press <kbd className="px-1 py-0.5 bg-slate-100 dark:bg-slate-700 rounded text-slate-500 dark:text-slate-300 font-mono text-[10px]">Enter</kbd> to send &nbsp;·&nbsp;
          <kbd className="px-1 py-0.5 bg-slate-100 dark:bg-slate-700 rounded text-slate-500 dark:text-slate-300 font-mono text-[10px]">Shift+Enter</kbd> for newline
        </p>
      </div>
    </div>
  );
}
