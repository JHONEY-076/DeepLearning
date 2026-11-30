Add-Type -AssemblyName System.Drawing
$inv = [Globalization.CultureInfo]::InvariantCulture
$trainIds = @{}
Import-Csv 'processed_fd001/engine_split.csv' | Where-Object split -eq 'train' | ForEach-Object { $trainIds[[int]$_.engine_id] = $true }
$engines = @{}
foreach ($line in [IO.File]::ReadLines((Join-Path $PWD 'CMAPSSData/train_FD001.txt'))) {
    $parts = $line.Trim() -split '\s+'
    $id = [int]$parts[0]
    if (-not $trainIds.ContainsKey($id)) { continue }
    if (-not $engines.ContainsKey($id)) { $engines[$id] = [Collections.Generic.List[object]]::new() }
    $values = [double[]]::new(21)
    for ($s=0; $s -lt 21; $s++) { $values[$s] = [double]::Parse($parts[$s+5],$inv) }
    $engines[$id].Add($values)
}
$stats = @{}
Import-Csv 'processed_fd001/sensor_statistics_train.csv' | ForEach-Object { $stats[$_.sensor] = $_ }
$names = @('T2','T24','T30','T50','P2','P15','P30','Nf','Nc','epr','Ps30','phi','NRf','NRc','BPR','farB','htBleed','Nf_dmd','PCNfR_dmd','W31','W32')
function Draw-Sensors($numbers,$filename,$title,$subtitle) {
    $rows = [int][Math]::Ceiling($numbers.Count/3.0)
    $bitmap = [Drawing.Bitmap]::new(1650,(205+$rows*305))
    $g = [Drawing.Graphics]::FromImage($bitmap)
    $g.Clear([Drawing.Color]::White)
    $g.SmoothingMode = 'AntiAlias'
    $g.TextRenderingHint = 'AntiAliasGridFit'
    $titleFont = [Drawing.Font]::new('Malgun Gothic',25,[Drawing.FontStyle]::Bold)
    $font = [Drawing.Font]::new('Malgun Gothic',13)
    $heading = [Drawing.Font]::new('Malgun Gothic',16,[Drawing.FontStyle]::Bold)
    $small = [Drawing.Font]::new('Malgun Gothic',11)
    $ink = [Drawing.Brushes]::DarkSlateGray
    $faint = [Drawing.Pen]::new([Drawing.Color]::FromArgb(42,72,124,170),1)
    $strong = [Drawing.Pen]::new([Drawing.Color]::FromArgb(15,85,170),2)
    $grid = [Drawing.Pen]::new([Drawing.Color]::FromArgb(225,231,237),1)
    $g.DrawString($title,$titleFont,$ink,35,20)
    $g.DrawString($subtitle,$font,$ink,35,74)
    $g.DrawString('옅은 선: 학습 엔진 80대 각각의 기록   |   진한 선: 2번 엔진   |   축: 운전 사이클 / 원본 센서값',$font,$ink,35,108)
    for($p=0;$p -lt $numbers.Count;$p++) {
        $s = $numbers[$p]; $key = 'sensor_{0:00}' -f $s
        $st = $stats[$key]
        $min = [double]::Parse($st.min,$inv); $max = [double]::Parse($st.max,$inv)
        $pad = ($max-$min)*0.08
        if($pad -eq 0) { $pad = [Math]::Max([Math]::Abs($min)*0.005,0.005) }
        $low = $min-$pad; $high=$max+$pad
        $left = 35+($p%3)*540; $top=165+[Math]::Floor($p/3)*305
        $g.DrawString(('{0}  ({1})' -f $key,$names[$s-1]),$heading,$ink,$left,$top)
        $g.DrawString(('범위 {0} ~ {1}  |  서로 다른 값 {2}개' -f $st.min,$st.max,$st.nunique),$small,$ink,$left,($top+33))
        $x0=$left+90; $y0=$top+68; $w=405; $h=170
        for($t=0;$t -le 2;$t++) {
            $yy=$y0+$h*$t/2
            $g.DrawLine($grid,[single]$x0,[single]$yy,[single]($x0+$w),[single]$yy)
            $label=($high-($high-$low)*$t/2).ToString('G6',$inv)
            $g.DrawString($label,$small,$ink,$left,[single]($yy-9))
        }
        foreach($id in ($engines.Keys | Sort-Object)) {
            $records=$engines[$id]
            $points=[Drawing.PointF[]]::new($records.Count)
            for($j=0;$j -lt $records.Count;$j++) {
                $points[$j]=[Drawing.PointF]::new([single]($x0+$w*$j/361),[single]($y0+$h-($records[$j][$s-1]-$low)/($high-$low)*$h))
            }
            $g.DrawLines($faint,$points)
        }
        $records=$engines[2]; $points=[Drawing.PointF[]]::new($records.Count)
        for($j=0;$j -lt $records.Count;$j++) { $points[$j]=[Drawing.PointF]::new([single]($x0+$w*$j/361),[single]($y0+$h-($records[$j][$s-1]-$low)/($high-$low)*$h)) }
        $g.DrawLines($strong,$points)
        foreach($cycle in @(1,100,200,300,362)) { $xx=$x0+$w*($cycle-1)/361; $g.DrawString([string]$cycle,$small,$ink,[single]($xx-10),[single]($y0+$h+5)) }
    }
    $g.DrawString('학습 데이터 16,561행 기준 · 센서별 세로축 범위가 다름 · 표준화 이전 값 · 출처: 로컬 FD001 원본 및 센서 통계',$small,$ink,35,($bitmap.Height-35))
    $bitmap.Save((Join-Path $PWD $filename),[Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bitmap.Dispose()
}
Draw-Sensors @(1,5,10,16,18,19) 'FD001_excluded_sensors.png' '입력에서 제외한 센서 6개' '학습 엔진 80대에서 값이 모두 일정하므로, 각 센서의 기록이 수평선으로 겹칩니다.'
Draw-Sensors @(2,3,4,6,7,8,9,11,12,13,14,15,17,20,21) 'FD001_used_sensors.png' '모델 입력에 사용한 센서 15개' '학습 엔진 80대에서 값이 변하는 센서입니다. 변화가 작아도 완전히 일정하지 않으면 포함했습니다.'
Write-Output 'Created FD001_excluded_sensors.png and FD001_used_sensors.png'
