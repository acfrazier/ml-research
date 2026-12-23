manifest {
    apiVersion = 2,
    name = "Gargoyle Patrol & Audit",
    version = "1.0.0",
    author = "dave",
    description = "Audits equipment, hunts Gargoyles with aggressive melee, and falls back to attacker retaliation.",
    category = "Combat",
    tags = { "slayer", "gargoyles", "melee" },
    settings = {
        food = { type = "string", default = "Shark", label = "Food" },
    },
    capabilities = {},
}

local metrics = { kills = 0, damage = 0, potions = 0 }
local audited = false

return {
    tick = function(api: Api)
        if not audited then
            local worn = api.equipment.items()
            if #worn == 0 then api.stop("No combat gear equipped") end
            audited = true
        end
        local foodName = api.settings.str("food", "Shark")
        if api.inventory.count(foodName) == 0 then
            api.stop("Out of " .. foodName)
        end
        local out = api.combat.fight({
            target = { npc = "Gargoyle" },
            pick = "nearest",
            notTargetingOthers = true,
            radius = 15,
            lostRadius = 24,
            style = "melee",
            meleeMode = "aggressive",
            prayer = true,
            food = true,
            potions = true,
            retaliate = true,
        })
        if out.kind == "done" and out.value and out.value.report then
            local r = out.value.report
            metrics.damage += r.damageTaken
            metrics.potions += r.prayerDoses + r.boostDoses
            if r["end"] == "killed" then
                metrics.kills += 1
            elseif r["end"] == "no-target" then
                api.combat.fight({ target = { attackers = "npcs" }, style = "melee", food = true })
            end
            api.log("Gargoyle:", r["end"], "swings:", r.swings, "food:", r.food, "potions:", metrics.potions)
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(18, 18, 22, 0.8)"
        ctx:fillRect(10, 10, 224, 52)
        ctx.fillStyle = "#d8dce6"
        ctx.font = "12px sans-serif"
        ctx:fillText("Gargoyles  kills: " .. metrics.kills, 18, 28)
        ctx:fillText("Dmg: " .. metrics.damage .. "  Doses: " .. metrics.potions, 18, 48)
    end,
    onStop = function(reason: string)
        api.log("Gargoyle patrol ended:", reason, "kills:", metrics.kills)
    end,
}
