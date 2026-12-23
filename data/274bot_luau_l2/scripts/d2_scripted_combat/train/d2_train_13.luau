manifest {
    apiVersion = 2,
    name = "Hobgoblin Adaptive Melee",
    version = "1.0.0",
    author = "alice",
    description = "Dynamically balances Attack, Strength, and Defence on Hobgoblins by choosing the lowest melee mode.",
    category = "Combat",
    tags = { "melee", "adaptive", "training" },
    settings = {
        use_food = { type = "boolean", default = true, label = "Auto Eat" },
    },
    capabilities = {},
}

local HOB_PEN = { min_x = 2900, min_z = 3284, max_x = 2920, max_z = 3304, level = 0 }
local activeMode = "accurate"
local totalXp = 0

local function pickLowestMeleeMode(api: Api): "accurate" | "aggressive" | "defensive"
    local atk = api.stat("attack")
    local str = api.stat("strength")
    local def = api.stat("defence")
    local a = atk and atk.base or 99
    local s = str and str.base or 99
    local d = def and def.base or 99
    totalXp = (atk and atk.xp or 0) + (str and str.xp or 0) + (def and def.xp or 0)
    if a <= s and a <= d then return "accurate" end
    if s <= d then return "aggressive" end
    return "defensive"
end

return {
    tick = function(api: Api)
        activeMode = pickLowestMeleeMode(api)
        local res = api.combat.fight({
            target = { npc = "Hobgoblin" },
            pick = "nearest",
            area = HOB_PEN,
            radius = 12,
            lostRadius = 20,
            style = "melee",
            meleeMode = activeMode,
            food = api.settings.bool("use_food", true),
        })
        if res.kind == "done" and res.value and res.value.report then
            api.log("Hobgoblin (", activeMode, "):", res.value.report["end"])
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(12, 22, 16, 0.78)"
        ctx:fillRect(10, 10, 226, 52)
        ctx.fillStyle = "#b4f8c8"
        ctx.font = "12px sans-serif"
        ctx:fillText("Adaptive Mode: " .. activeMode, 18, 28)
        ctx:fillText("Combined Melee XP: " .. totalXp, 18, 48)
    end,
}
