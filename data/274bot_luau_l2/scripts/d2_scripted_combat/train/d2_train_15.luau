manifest {
    apiVersion = 2,
    name = "Barrows Hybrid Scripted Switch",
    version = "1.0.0",
    author = "carol",
    description = "Alternates between Fire Blast magic and accurate melee in Barrows crypts with equipment swaps.",
    category = "Combat",
    tags = { "barrows", "magic", "melee", "hybrid" },
    settings = {
        start_magic = { type = "boolean", default = true, label = "Open With Magic" },
    },
    capabilities = {},
}

local useMagic = true
local initialized = false
local totals = { casts = 0, swings = 0 }

return {
    tick = function(api: Api)
        if not initialized then
            useMagic = api.settings.bool("start_magic", true)
            initialized = true
        end
        local res
        if useMagic then
            api.equipment.remove("Rune full helm")
            res = api.combat.fight({
                target = { npc = { "Ahrim the Blighted", "Karil the Tainted", "Lesser demon" } },
                pick = "nearest",
                style = "magic",
                spells = { "Fire Blast", "Fire Bolt" },
                fallbackSpells = true,
                prayer = true,
                food = true,
                budgetTicks = 180,
            })
        else
            if api.inventory.count("Rune scimitar") > 0 then
                api.equipment.wear("Rune scimitar")
            end
            res = api.combat.fight({
                target = { npc = { "Ahrim the Blighted", "Karil the Tainted", "Lesser demon" } },
                pick = "nearest",
                style = "melee",
                meleeMode = "accurate",
                prayer = true,
                food = true,
                potions = true,
                budgetTicks = 180,
            })
        end
        if res.kind == "done" and res.value and res.value.report then
            totals.casts += res.value.report.casts
            totals.swings += res.value.report.swings
        end
        useMagic = not useMagic
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(18, 10, 32, 0.78)"
        ctx:fillRect(10, 10, 224, 52)
        ctx.fillStyle = "#d8b4ff"
        ctx.font = "12px sans-serif"
        ctx:fillText("Hybrid phase: " .. (useMagic and "Magic" or "Melee"), 18, 28)
        ctx:fillText("Casts: " .. totals.casts .. "  Swings: " .. totals.swings, 18, 48)
    end,
    onStop = function(reason: string)
        api.log("Hybrid stopped:", reason, "casts:", totals.casts, "swings:", totals.swings)
    end,
}
