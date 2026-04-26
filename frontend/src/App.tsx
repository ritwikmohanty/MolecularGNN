import React from 'react';
import { BrowserRouter, Routes, Route, NavLink } from 'react-router-dom';
import { FlaskConical } from 'lucide-react';
import { Home } from './pages/Home';
import { Predict } from './pages/Predict';
import { About } from './pages/About';

const NAV_LINKS = [
  { to: '/', label: 'Home', end: true },
  { to: '/predict', label: 'Predict', end: false },
  { to: '/about', label: 'About', end: false },
];

const Nav: React.FC = () => (
  <nav className="sticky top-0 z-50 bg-slate-950/90 backdrop-blur border-b border-slate-800">
    <div className="max-w-6xl mx-auto px-4 h-14 flex items-center justify-between">
      <NavLink to="/" className="flex items-center gap-2 font-bold text-white">
        <FlaskConical className="w-5 h-5 text-indigo-400" />
        MolecularGNN
      </NavLink>
      <div className="flex items-center gap-1">
        {NAV_LINKS.map((l) => (
          <NavLink
            key={l.to}
            to={l.to}
            end={l.end}
            className={({ isActive }) =>
              `px-4 py-1.5 rounded-lg text-sm transition ${
                isActive
                  ? 'text-white bg-slate-800'
                  : 'text-slate-400 hover:text-white hover:bg-slate-800/50'
              }`
            }
          >
            {l.label}
          </NavLink>
        ))}
      </div>
    </div>
  </nav>
);

const App: React.FC = () => (
  <BrowserRouter>
    <Nav />
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="/predict" element={<Predict />} />
      <Route path="/about" element={<About />} />
    </Routes>
  </BrowserRouter>
);

export default App;
