# A tiny, disposable WinForms window used only by test_desktop_automation.py.
# WinForms controls properly implement UI Automation providers (unlike Tk,
# which was tried first and doesn't expose its widgets to UIA at all --
# confirmed live before switching to this).
param([string]$Title)

Add-Type -AssemblyName System.Windows.Forms

$form = New-Object System.Windows.Forms.Form
$form.Text = $Title
$form.Width = 320
$form.Height = 160

$textBox = New-Object System.Windows.Forms.TextBox
$textBox.AccessibleName = "NameEntry"
$textBox.Top = 20
$textBox.Left = 20
$textBox.Width = 250
$form.Controls.Add($textBox)

$button = New-Object System.Windows.Forms.Button
$button.Text = "Submit"
$button.Top = 60
$button.Left = 20
$form.Controls.Add($button)

[System.Windows.Forms.Application]::Run($form)
