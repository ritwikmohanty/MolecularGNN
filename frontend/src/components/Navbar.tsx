import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Code } from 'lucide-react';

const GithubIcon = (props: React.SVGProps<SVGSVGElement>) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {...props}>
    <path d="M15 22v-4a4.8 4.8 0 0 0-1-3.2c3 0 6-2 6-5.5.08-1.25-.27-2.48-1-3.5.28-1.15.28-2.35 0-3.5 0 0-1 0-3 1.5-2.64-.5-5.36-.5-8 0C6 2 5 2 5 2c-.3 1.15-.3 2.35 0 3.5A5.403 5.403 0 0 0 4 9c0 3.5 3 5.5 6 5.5-.39.49-.68 1.05-.85 1.65-.17.6-.22 1.23-.15 1.85v4" />
    <path d="M9 18c-4.51 2-5-2-7-2" />
  </svg>
);

export const Navbar: React.FC = () => {
  const location = useLocation();

  const isActive = (path: string) => location.pathname === path;

  return (
    <header className="sticky top-0 z-50 flex-none flex items-center justify-between px-6 py-4 border-b border-slate-800 bg-[#000000]/80 backdrop-blur-md text-sm relative">
      <Link to="/" className="flex items-center gap-2 text-white font-bold tracking-tight text-lg hover:text-indigo-400 transition-colors">
        <Code className="w-5 h-5 text-indigo-500" /> MolecularGNN
      </Link>
      
      <nav className="hidden md:flex items-center gap-8 text-slate-400 font-medium absolute left-1/2 -translate-x-1/2">
        <Link 
          to="/about" 
          className={`hover:text-white transition-colors ${isActive('/about') ? 'text-white border-b-2 border-indigo-500 pb-0.5' : ''}`}
        >
          Architecture & Results
        </Link>
        <Link 
          to="/predict" 
          className={`hover:text-white transition-colors ${isActive('/predict') ? 'text-white border-b-2 border-indigo-500 pb-0.5' : ''}`}
        >
          Playground
        </Link>
      </nav>

      <div className="flex items-center gap-4">
        <a 
          href="https://github.com" 
          target="_blank" 
          rel="noopener noreferrer" 
          className="flex items-center text-slate-400 hover:text-white transition-colors p-2"
        >
          <GithubIcon className="w-5 h-5" />
        </a>
      </div>
    </header>
  );
};
