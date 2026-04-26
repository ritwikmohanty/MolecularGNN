const fs = require('fs');
const path = require('path');

function processDir(dir) {
  const files = fs.readdirSync(dir);
  for (const file of files) {
    const fullPath = path.join(dir, file);
    if (fs.statSync(fullPath).isDirectory()) {
      processDir(fullPath);
    } else if (fullPath.endsWith('.tsx') || fullPath.endsWith('.ts') || fullPath.endsWith('.css')) {
      let content = fs.readFileSync(fullPath, 'utf8');
      let originalContent = content;
      
      // Remove rounded classes
      content = content.replace(/\brounded(?:-(?:sm|md|lg|xl|2xl|3xl|full|none|t|r|b|l|tl|tr|bl|br)(?:-[a-z0-9]+)*)?\b/g, '');
      
      // Remove bg-gradient classes and from/via/to classes
      content = content.replace(/\bbg-gradient-to-[a-z]+\b/g, '');
      content = content.replace(/\bfrom-[a-z0-9]+(?:-\d+(?:\/\d+)?)?\b/g, '');
      content = content.replace(/\bvia-[a-z0-9]+(?:-\d+(?:\/\d+)?)?\b/g, '');
      content = content.replace(/\bto-[a-z0-9]+(?:-\d+(?:\/\d+)?)?\b/g, '');
      content = content.replace(/\bto-transparent\b/g, '');
      content = content.replace(/\banimate-gradient-x\b/g, '');
      
      // Clean up multiple spaces inside classNames
      content = content.replace(/className="\s+/g, 'className="');
      content = content.replace(/\s+"/g, '"');
      content = content.replace(/  +/g, ' ');

      if (content !== originalContent) {
          fs.writeFileSync(fullPath, content);
          console.log(`Updated ${fullPath}`);
      }
    }
  }
}

processDir('./src');
