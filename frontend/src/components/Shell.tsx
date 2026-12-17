import React from 'react';
import { NavLink, Link, useLocation } from 'react-router-dom';
import { motion } from 'framer-motion';

export const REPO_URL = 'https://github.com/ritwikmohanty/MolecularGNN';

const LINKS = [
  { to: '/', label: 'Overview', short: 'Overview' },
  { to: '/playground', label: 'Playground', short: 'Playground' },
  { to: '/method', label: 'Method & results', short: 'Method' },
];

export const Mark: React.FC<{ className?: string }> = ({ className }) => (
  <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
    <g stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
      <line x1="8" y1="22" x2="16" y2="9" />
      <line x1="16" y1="9" x2="24" y2="22" />
    </g>
    <circle cx="8" cy="22" r="3.6" fill="currentColor" />
    <circle cx="16" cy="9" r="3.6" fill="currentColor" />
    <circle cx="24" cy="22" r="4" fill="#d0402f" />
  </svg>
);

const GithubIcon: React.FC<{ className?: string }> = ({ className }) => (
  <svg viewBox="0 0 16 16" className={className} aria-hidden="true" fill="currentColor">
    <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
  </svg>
);

export const Nav: React.FC = () => {
  const { pathname } = useLocation();
  return (
    <header className="sticky top-0 z-40 border-b border-rule/80 bg-paper/85 backdrop-blur-md backdrop-saturate-150">
      <div className="mx-auto flex h-14 max-w-[1200px] items-center justify-between gap-4 px-5 sm:px-8">
        <Link to="/" className="flex items-center gap-2 text-[15px] font-semibold tracking-[-0.01em] text-ink">
          <Mark className="h-6 w-6 text-ink" />
          <span className="hidden sm:inline">MolecularGNN</span>
        </Link>

        <nav aria-label="Primary" className="flex items-center gap-1">
          {LINKS.map((l) => {
            const active = l.to === '/' ? pathname === '/' : pathname.startsWith(l.to);
            return (
              <NavLink
                key={l.to}
                to={l.to}
                className={`relative rounded-full px-3 py-1.5 text-[14px] font-medium transition-colors ${
                  active ? 'text-ink' : 'text-graphite hover:text-ink'
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="nav-active"
                    className="absolute inset-0 rounded-full bg-wash"
                    transition={{ type: 'spring', stiffness: 480, damping: 38 }}
                  />
                )}
                <span className="relative hidden md:inline">{l.label}</span>
                <span className="relative md:hidden">{l.short}</span>
              </NavLink>
            );
          })}
          <a
            href={REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="ml-1 rounded-full p-2 text-graphite transition-colors hover:bg-wash hover:text-ink"
            aria-label="Source on GitHub"
          >
            <GithubIcon className="h-[18px] w-[18px]" />
          </a>
        </nav>
      </div>
    </header>
  );
};

export const Footer: React.FC = () => (
  <footer className="mt-auto border-t border-rule">
    <div className="mx-auto flex max-w-[1200px] flex-col gap-3 px-5 py-8 text-[13px] text-graphite sm:flex-row sm:items-center sm:justify-between sm:px-8">
      <p className="max-w-xl">
        A student research project. Every benchmark number on this site is generated from logged training runs, not typed
        by hand.
      </p>
      <div className="flex gap-5">
        <a href={REPO_URL} className="link-quiet" target="_blank" rel="noopener noreferrer">
          Source
        </a>
        <a href={`${REPO_URL}/blob/main/backend/experiments/RESULTS.md`} className="link-quiet" target="_blank" rel="noopener noreferrer">
          Per-seed results
        </a>
      </div>
    </div>
  </footer>
);
