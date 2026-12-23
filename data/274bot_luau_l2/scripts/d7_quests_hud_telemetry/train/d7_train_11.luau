manifest {
    apiVersion = 2,
    name = "Gathering Trifecta Dashboard",
    version = "1.0.0",
    author = "skiller-hud",
    description = "Displays gathering skill levels, XP, backpack space, and run status.",
    category = "Telemetry",
    tags = { "gathering", "stats", "hud" },
    settings = {
        ticks = { type = "number", default = 3, min = 1, max = 12, label = "Snapshot ticks" },
    },
    capabilities = {},
}

local SKILLS = { "Woodcutting", "Mining", "Fishing", "Fletching", "Firemaking" }
local snapRows: { { name: string, lvl: number, xp: number } } = {}
local freeSlots = 0
local runEnergy = 0
local runEnabled = false

return {
    tick = function(api: Api)
        snapRows = {}
        for _, sk in ipairs(SKILLS) do
            local s = api.stat(sk)
            if s ~= nil then
                table.insert(snapRows, { name = sk, lvl = s.base, xp = s.xp })
            end
        end
        freeSlots = api.inventory.free()
        runEnergy = api.status.runEnergy()
        runEnabled = api.status.runEnabled()

        if api.status.tick() >= api.settings.num("ticks", 3) then
            api.stop("Gathering telemetry captured")
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(17, 24, 39, 0.88)"
        ctx:fillRect(12, 12, 248, 152)

        local header = ctx:createLinearGradient(12, 12, 260, 36)
        header:addColorStop(0, "#065f46")
        header:addColorStop(1, "#0f766e")
        ctx.fillStyle = header
        ctx:fillRect(12, 12, 248, 24)

        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#ecfdf5"
        ctx:fillText("Gathering Skills & Bag", 20, 29)

        ctx.font = "11px monospace"
        for i, row in ipairs(snapRows) do
            local y = 38 + i * 18
            ctx.fillStyle = "#f1f5f9"
            ctx:fillText(string.format("%-11s L%2d", row.name, row.lvl), 20, y)
            local xpTxt = tostring(row.xp) .. " xp"
            local ok, m = pcall(function() return ctx:measureText(xpTxt) end)
            local w = if ok and m ~= nil then m.width else #xpTxt * 7
            ctx.fillStyle = "#94a3b8"
            ctx:fillText(xpTxt, 250 - w, y)
        end

        ctx.strokeStyle = "#334155"
        ctx.lineWidth = 1
        ctx:beginPath()
        ctx:moveTo(20, 136)
        ctx:lineTo(250, 136)
        ctx:stroke()

        ctx.fillStyle = "#a7f3d0"
        ctx:fillText(string.format("Free:%d | Run:%d%% (%s)", freeSlots, runEnergy, if runEnabled then "ON" else "OFF"), 20, 154)
    end,
    onStop = function(reason: string)
        api.log("Gathering HUD stopped:", reason, "free=" .. tostring(freeSlots))
    end,
}
