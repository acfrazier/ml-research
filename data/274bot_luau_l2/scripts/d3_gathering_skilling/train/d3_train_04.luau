manifest {
    apiVersion = 2,
    name = "Campfire Log Burner",
    version = "1.0",
    author = "EmberWorks",
    description = "Light carried logs with a tinderbox while watching animation state.",
    category = "Skilling",
    tags = { "firemaking", "inventory" },
    settings = {
        logName = { type = "string", default = "Logs", label = "Log type" },
        quota = { type = "number", default = 3, min = 1, max = 27, label = "Fires to light" },
    },
    capabilities = {},
}

local lit = 0
local startXp = -1

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local fm = api.stat("firemaking")
        if startXp < 0 and fm ~= nil then
            startXp = fm.xp
        end
        if api.status.animating() then
            api.wait()
            return
        end
        local logName = api.settings.str("logName", "Logs")
        local quota = api.settings.num("quota", 3)
        if lit >= quota then
            api.stop("Firemaking quota reached: " .. tostring(lit))
        end
        if api.inventory.count("Tinderbox") == 0 or api.inventory.count(logName) == 0 then
            api.stop("Missing Tinderbox or " .. logName)
        end
        api.inventory.useOn("Tinderbox", logName)
        lit += 1
        api.log("Lit fire #" .. tostring(lit), "remaining logs:", api.inventory.count(logName))
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        local fm = api.stat("firemaking")
        local gained = if fm ~= nil and startXp >= 0 then fm.xp - startXp else 0
        ctx.fillStyle = "rgba(32, 16, 10, 0.75)"
        ctx:fillRect(10, 10, 210, 46)
        ctx.fillStyle = "#ff9944"
        ctx.font = "12px sans-serif"
        ctx:fillText(string.format("Fires lit: %d / %d", lit, api.settings.num("quota", 3)), 18, 28)
        ctx.fillStyle = "#ffffff"
        ctx:fillText(string.format("Firemaking XP gained: %d", gained), 18, 46)
    end,
}
