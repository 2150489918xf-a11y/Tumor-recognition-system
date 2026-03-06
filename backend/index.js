const express = require('express');
const cors = require('cors');
const multer = require('multer');
const path = require('path');
const { spawnSync } = require('child_process');

const app = express();
const port = 3001;

// 中间件
app.use(cors());
app.use(express.json());

// 文件上传配置
const storage = multer.diskStorage({
  destination: function (req, file, cb) {
    cb(null, 'uploads/');
  },
  filename: function (req, file, cb) {
    cb(null, Date.now() + path.extname(file.originalname));
  }
});

const upload = multer({ storage: storage });

// 创建上传目录
const fs = require('fs');
if (!fs.existsSync('uploads')) {
  fs.mkdirSync('uploads');
}

// 路由
app.get('/', (req, res) => {
  res.send('Backend server is running!');
});

app.post('/api/upload', upload.single('image'), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No file uploaded' });
  }
  res.json({ file: req.file });
});

app.post('/api/predict', upload.single('image'), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No file uploaded' });
  }

  try {
    // 调用Python脚本进行预测
    const pythonProcess = spawnSync('python', [
      path.join(__dirname, 'predict.py'),
      req.file.path
    ]);

    if (pythonProcess.error) {
      return res.status(500).json({ error: 'Error running prediction' });
    }

    const result = pythonProcess.stdout.toString().trim();
    const prediction = parseInt(result);
    
    // 映射预测结果
    const label = prediction === 0 ? 'No tumor' : 'Tumor detected';
    
    res.json({ 
      prediction: prediction,
      label: label
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// 启动服务器
app.listen(port, () => {
  console.log(`Backend server running at http://localhost:${port}`);
});
