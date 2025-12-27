import { useLocation } from "wouter";
import { useEffect } from "react";

export default function Home() {
  const [, setLocation] = useLocation();

  useEffect(() => {
    setLocation("/dashboard");
  }, [setLocation]);

  return (
    <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900">
      <div className="text-white text-center">
        <h1 className="text-4xl font-bold mb-4">Loading IDS Dashboard...</h1>
        <p className="text-slate-400">Redirecting to threat detection system</p>
      </div>
    </div>
  );
}
